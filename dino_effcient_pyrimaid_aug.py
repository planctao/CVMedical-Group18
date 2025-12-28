#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import random
import csv
import math
from collections import Counter

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision.models.feature_extraction import create_feature_extractor

# --- 混合精度与LoRA ---
from torch.cuda.amp import autocast, GradScaler
try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    raise ImportError("请先安装 PEFT 库: pip install peft")

# ===================== 🔴 1. 路径与参数配置 (请修改这里) =====================

DATA_ROOT = "/root/organizedimages"
OUTPUT_DIR = "/root/MedicalCV/exp/dino_pyrimaid_aug"

DINO_REPO_PATH = "/root/dinov2"
DINO_WEIGHTS_PATH = "/root/dinov2_vitb14_pretrain.pth"

# 训练超参数
BATCH_SIZE = 16       # 2080Ti 建议 16，若 OOM 改为 8
NUM_EPOCHS = 40
LR = 2e-4             # 初始学习率
WEIGHT_DECAY = 0.01   # 【修改】增大 Weight Decay 以防止过拟合 (原 1e-4)
IMG_SIZE = 224
NUM_WORKERS = 4
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===================== 2. 基础工具 =====================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

class SafeImageDataset(Dataset):
    """带容错机制的数据集加载"""
    def __init__(self, img_paths, labels, transform=None):
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform
        self.fallback_img = Image.new('RGB', (IMG_SIZE, IMG_SIZE))

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = self.img_paths[idx]
        label = self.labels[idx]
        try:
            with open(path, 'rb') as f:
                img = Image.open(f).convert("RGB")
        except Exception as e:
            print(f"Warning: Error loading {path}, utilizing fallback black image.")
            img = self.fallback_img
        
        if self.transform is not None:
            img = self.transform(img)
        return img, label

# ===================== 3. 数据准备与增强 =====================

print("Scanning dataset...")
base_dataset = ImageFolder(DATA_ROOT)
all_paths = [s[0] for s in base_dataset.samples]
all_labels = [s[1] for s in base_dataset.samples]
class_names = base_dataset.classes
num_classes = len(class_names)

# 数据划分
indices = np.arange(len(all_labels))
trainval_idx, test_idx, trainval_y, test_y = train_test_split(
    indices, all_labels, test_size=0.2, stratify=all_labels, random_state=SEED
)
train_idx, val_idx, train_y, val_y = train_test_split(
    trainval_idx, trainval_y, test_size=0.125, stratify=trainval_y, random_state=SEED # 0.1 of total
)

print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

train_paths = [all_paths[i] for i in train_idx]
val_paths   = [all_paths[i] for i in val_idx]
test_paths  = [all_paths[i] for i in test_idx]

# 计算类别权重
counts = Counter(train_y)
weights = np.array([counts[i] for i in range(num_classes)], dtype=np.float32)
class_weights = 1.0 / np.log1p(weights)
class_weights_tensor = torch.tensor(class_weights / class_weights.mean(), dtype=torch.float32, device=device)

# --- 【修改】增强的数据增强策略 ---
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = T.Compose([
    T.Resize((256, 256)),
    T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)), # 稍微放宽缩放范围
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(30), # 增加旋转幅度
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    T.ToTensor(),
    T.Normalize(mean, std),
    # 【新增】随机擦除：强迫模型关注局部特征，不依赖整体轮廓
    T.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0)
])

test_tf = T.Compose([
    T.Resize((256, 256)),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(mean, std)
])

train_loader = DataLoader(SafeImageDataset(train_paths, train_y, train_tf), 
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(SafeImageDataset(val_paths, val_y, test_tf), 
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(SafeImageDataset(test_paths, test_y, test_tf), 
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# ===================== 4. 模型定义 (含修复) =====================

class PyramidDinoEffNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        
        # --- A. EfficientNet Backbone ---
        print("Initializing EfficientNet-B0...")
        eff_base = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        # 【修复关键点】将 features.8 改为 features.7
        # features.7 的输出通道是 320，刚好对应 High Level 特征
        self.eff_extractor = create_feature_extractor(
            eff_base, 
            return_nodes={'features.3': 'low', 'features.5': 'mid', 'features.7': 'high'}
        )
        
        # --- B. DINOv2 Backbone (LoRA) ---
        print(f"Loading DINOv2 from local...")
        try:
            self.base_dino = torch.hub.load(DINO_REPO_PATH, 'dinov2_vitb14', source='local', pretrained=False)
            state_dict = torch.load(DINO_WEIGHTS_PATH, map_location='cpu')
            self.base_dino.load_state_dict(state_dict)
        except Exception as e:
            raise RuntimeError(f"DINO加载失败: {e}")

        # LoRA 配置
        peft_config = LoraConfig(r=16, lora_alpha=16, target_modules=["qkv"], lora_dropout=0.1, bias="none")
        self.dino = get_peft_model(self.base_dino, peft_config)
        
        # --- C. 投影与融合层 ---
        # 对应 EfficientNet 的通道数: 40, 112, 320
        self.proj_low  = nn.Conv2d(768, 40, 1)
        self.proj_mid  = nn.Conv2d(768, 112, 1)
        self.proj_high = nn.Conv2d(768, 320, 1) # 这里 320 与 features.7 对齐

        self.fusion_low  = self._sep_conv(40)
        self.fusion_mid  = self._sep_conv(112)
        self.fusion_high = self._sep_conv(320)

        # --- D. 分类头 ---
        # 【修改】Dropout 提高到 0.5
        total_dim = 40 + 112 + 320
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.5), 
            nn.Linear(512, num_classes)
        )

    def _sep_conv(self, dim):
        return nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU()
        )

    def forward(self, x):
        # 1. EffNet 特征
        eff_feats = self.eff_extractor(x)
        f_low, f_mid, f_high = eff_feats['low'], eff_feats['mid'], eff_feats['high']
        
        # 2. DINO 特征
        dino_out = self.dino.forward_features(x)
        patch_tokens = dino_out['x_norm_patchtokens'] # [B, 256, 768]
        
        # Reshape [B, 768, 16, 16]
        B, N, C = patch_tokens.shape
        H = W = int(math.sqrt(N))
        dino_spatial = patch_tokens.permute(0, 2, 1).reshape(B, C, H, W)
        
        # 3. 金字塔注入
        d_low = F.interpolate(dino_spatial, size=f_low.shape[-2:], mode='bilinear', align_corners=False)
        fused_low = self.fusion_low(f_low + self.proj_low(d_low))
        
        d_mid = F.interpolate(dino_spatial, size=f_mid.shape[-2:], mode='bilinear', align_corners=False)
        fused_mid = self.fusion_mid(f_mid + self.proj_mid(d_mid))
        
        d_high = F.interpolate(dino_spatial, size=f_high.shape[-2:], mode='bilinear', align_corners=False)
        fused_high = self.fusion_high(f_high + self.proj_high(d_high))
        
        # 4. 全局池化与拼接
        p_low  = fused_low.mean(dim=(2, 3))
        p_mid  = fused_mid.mean(dim=(2, 3))
        p_high = fused_high.mean(dim=(2, 3))
        
        combined = torch.cat([p_low, p_mid, p_high], dim=1)
        return self.classifier(combined)

print("Building Model...")
model = PyramidDinoEffNet(num_classes=num_classes).to(device)

# ===================== 5. 训练循环 (含 Label Smoothing) =====================

# 【修改】加入 Label Smoothing = 0.1
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.1)

# 优化器
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                              lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
scaler = GradScaler()

def train_one_epoch(model, loader, optimizer, scaler):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for imgs, labels in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        
        with autocast():
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item() * imgs.size(0)
        # 计算 Acc 时，Label Smoothing 不影响 argmax，直接对比即可
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        
    return total_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    
    for imgs, labels in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        
        total_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        
    return total_loss / total, correct / total

# ===================== 6. 执行 =====================

best_acc = 0.0
log_file = os.path.join(OUTPUT_DIR, "training_log.csv")
history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

print(f"Starting training for {NUM_EPOCHS} epochs...")

with open(log_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Epoch', 'Train Loss', 'Train Acc', 'Val Loss', 'Val Acc'])

    for epoch in range(1, NUM_EPOCHS + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, optimizer, scaler)
        v_loss, v_acc = evaluate(model, val_loader)
        
        scheduler.step()
        
        history['train_loss'].append(t_loss)
        history['val_loss'].append(v_loss)
        history['train_acc'].append(t_acc)
        history['val_acc'].append(v_acc)
        
        writer.writerow([epoch, t_loss, t_acc, v_loss, v_acc])
        print(f"[Ep {epoch:02d}] T_Loss: {t_loss:.4f} T_Acc: {t_acc:.4f} | V_Loss: {v_loss:.4f} V_Acc: {v_acc:.4f}")
        
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))

print(f"Training finished. Best Val Acc: {best_acc:.4f}")

# 加载并测试
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_model.pth")))
test_loss, test_acc = evaluate(model, test_loader)
print(f"Test Set Accuracy: {test_acc:.4f}")

# 绘图
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train')
plt.plot(history['val_loss'], label='Val')
plt.title('Loss (with Label Smoothing)')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history['train_acc'], label='Train')
plt.plot(history['val_acc'], label='Val')
plt.title('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "curves.png"))