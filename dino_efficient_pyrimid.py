#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import random
import csv
import numpy as np
from PIL import Image
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import math
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
# 这是一个非常方便的工具，用于提取中间层
from torchvision.models.feature_extraction import create_feature_extractor

# 引入混合精度训练
from torch.cuda.amp import autocast, GradScaler
# 引入 LoRA (如果你想用的话，不想用可以在初始化时关闭)
from peft import LoraConfig, get_peft_model

import matplotlib.pyplot as plt

# ===================== 🔴 路径配置 =====================

DATA_ROOT = "/root/organizedimages"
OUTPUT_DIR = "/root/MedicalCV/exp/dino_pyrimaid"

DINO_REPO_PATH = "/root/dinov2"
DINO_WEIGHTS_PATH = "/root/dinov2_vitb14_pretrain.pth"

# ===================== 参数配置 =====================

# 训练超参数 (针对 2080Ti 优化)
BATCH_SIZE = 16       # 如果 OOM (爆显存)，请降为 8 或 12
NUM_EPOCHS = 40
LR = 2e-4             # 初始学习率
WEIGHT_DECAY = 1e-4
IMG_SIZE = 224        # 图片输入尺寸
NUM_WORKERS = 4       # 数据加载线程数
VAL_SPLIT = 0.1       # 验证集比例
TEST_SPLIT = 0.2      # 测试集比例
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===================== 2. 工具函数 & Dataset =====================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 保证实验可复现性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

class SafeImageDataset(Dataset):
    """
    带容错处理的数据集类，防止某张图片损坏导致训练中断
    """
    def __init__(self, img_paths, labels, transform=None):
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform
        # 创建一个纯黑图作为 fallback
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
            print(f"Warning: Error loading {path} ({e}), using black image.")
            img = self.fallback_img
        
        if self.transform is not None:
            img = self.transform(img)
        return img, label

# ===================== 3. 数据准备 =====================

print("Scanning dataset...")
base_dataset = ImageFolder(DATA_ROOT)
class_names = base_dataset.classes
all_paths = [s[0] for s in base_dataset.samples]
all_labels = [s[1] for s in base_dataset.samples]
num_classes = len(class_names)

print(f"Classes ({num_classes}): {class_names}")
print(f"Total images: {len(all_paths)}")

# 划分 Train / Val / Test
indices = np.arange(len(all_labels))
# 1. 切分出 Test
trainval_idx, test_idx, trainval_y, test_y = train_test_split(
    indices, all_labels, test_size=TEST_SPLIT, stratify=all_labels, random_state=SEED
)
# 2. 从剩余部分切分出 Val
val_real_ratio = VAL_SPLIT / (1.0 - TEST_SPLIT)
train_idx, val_idx, train_y, val_y = train_test_split(
    trainval_idx, trainval_y, test_size=val_real_ratio, stratify=trainval_y, random_state=SEED
)

print(f"Split sizes -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

train_paths = [all_paths[i] for i in train_idx]
val_paths   = [all_paths[i] for i in val_idx]
test_paths  = [all_paths[i] for i in test_idx]

# 计算类别权重 (处理长尾分布)
train_counts = Counter(train_y)
counts_arr = np.array([train_counts[i] for i in range(num_classes)], dtype=np.float32)
# 使用 Log 平滑权重
class_weights = 1.0 / np.log1p(counts_arr)
class_weights = class_weights / class_weights.mean()
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
print(f"Class Weights: {class_weights}")

# Transforms
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = T.Compose([
    T.Resize((256, 256)),
    T.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(), # 皮肤病变通常旋转无关
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.1, contrast=0.1),
    T.ToTensor(),
    T.Normalize(mean, std)
])

test_tf = T.Compose([
    T.Resize((256, 256)),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(mean, std)
])

# Loaders
train_loader = DataLoader(SafeImageDataset(train_paths, train_y, train_tf), 
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(SafeImageDataset(val_paths, val_y, test_tf), 
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(SafeImageDataset(test_paths, test_y, test_tf), 
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# ===================== 4. 核心模型: Pyramid DINO + EfficientNet =====================

class PyramidDinoEffNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        
        # --- A. EfficientNet Backbone (Feature Pyramid) ---
        print("Initializing EfficientNet-B0 backbone...")
        eff_base = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        # 修正点：将 features.8 改为 features.7，以匹配 320 通道
        self.eff_extractor = create_feature_extractor(
            eff_base, 
            return_nodes={'features.3': 'low', 'features.5': 'mid', 'features.7': 'high'}
        )
        
        # --- B. DINOv2 Backbone (LoRA) ---
        print(f"Loading local DINOv2 from {DINO_REPO_PATH}...")
        try:
            self.base_dino = torch.hub.load(DINO_REPO_PATH, 'dinov2_vitb14', source='local', pretrained=False)
            state_dict = torch.load(DINO_WEIGHTS_PATH, map_location='cpu')
            self.base_dino.load_state_dict(state_dict)
        except Exception as e:
            raise RuntimeError(f"DINO加载失败，请检查路径。错误: {e}")

        # 配置 LoRA
        print("Applying LoRA to DINOv2...")
        peft_config = LoraConfig(
            r=16, 
            lora_alpha=16, 
            target_modules=["qkv"], 
            lora_dropout=0.1, 
            bias="none"
        )
        self.dino = get_peft_model(self.base_dino, peft_config)
        self.dino_dim = 768

        # --- C. Fusion & Projection Layers ---
        # 这里的 320 现在能正确对应 features.7 的输出维度了
        self.proj_low  = nn.Conv2d(768, 40, 1)
        self.proj_mid  = nn.Conv2d(768, 112, 1)
        self.proj_high = nn.Conv2d(768, 320, 1)

        self.fusion_low  = self._sep_conv(40)
        self.fusion_mid  = self._sep_conv(112)
        self.fusion_high = self._sep_conv(320)

        # --- D. Classification Head ---
        # 40 + 112 + 320 = 472
        self.classifier = nn.Sequential(
            nn.Linear(472, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    def _sep_conv(self, dim):
        """创建一个轻量级的 Depthwise Separable Convolution 块"""
        return nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU()
        )

    def forward(self, x):
        # x: [B, 3, 224, 224]
        
        # 1. Get EfficientNet Features
        eff_feats = self.eff_extractor(x)
        f_low, f_mid, f_high = eff_feats['low'], eff_feats['mid'], eff_feats['high']
        
        # 2. Get DINO Features
        # DINO returns a dict. We need spatial tokens.
        dino_out = self.dino.forward_features(x)
        patch_tokens = dino_out['x_norm_patchtokens'] # [B, 256, 768]
        
        # Reshape to [B, 768, 16, 16]
        B, N, C = patch_tokens.shape
        H = W = int(math.sqrt(N))
        dino_spatial = patch_tokens.permute(0, 2, 1).reshape(B, C, H, W)
        
        # 3. Pyramid Injection
        # Low Level (Target 28x28)
        d_low = F.interpolate(dino_spatial, size=f_low.shape[-2:], mode='bilinear', align_corners=False)
        fused_low = self.fusion_low(f_low + self.proj_low(d_low))
        
        # Mid Level (Target 14x14)
        d_mid = F.interpolate(dino_spatial, size=f_mid.shape[-2:], mode='bilinear', align_corners=False)
        fused_mid = self.fusion_mid(f_mid + self.proj_mid(d_mid))
        
        # High Level (Target 7x7)
        d_high = F.interpolate(dino_spatial, size=f_high.shape[-2:], mode='bilinear', align_corners=False)
        fused_high = self.fusion_high(f_high + self.proj_high(d_high))
        
        # 4. Global Pooling & Concatenation
        # [B, C, H, W] -> [B, C]
        p_low  = fused_low.mean(dim=(2, 3))
        p_mid  = fused_mid.mean(dim=(2, 3))
        p_high = fused_high.mean(dim=(2, 3))
        
        combined = torch.cat([p_low, p_mid, p_high], dim=1) # [B, 472]
        
        return self.classifier(combined)

# 初始化模型
print("Building Model...")
model = PyramidDinoEffNet(num_classes=num_classes).to(device)

# 打印参数统计
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model Created. Trainable Params: {trainable_params/1e6:.2f} M")

# ===================== 5. 训练 Loop =====================

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
# 收集所有需要训练的参数 (EffNet + LoRA + Fusion Layers)
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                              lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
scaler = GradScaler() # 混合精度

def train_one_epoch(model, loader, optimizer, scaler):
    model.train()
    # 注意: PEFT 库会自动处理 LoRA 层的 train/eval 状态，不需要手动 model.dino.eval()
    
    total_loss, correct, total = 0, 0, 0
    
    for imgs, labels in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        # AMP 上下文
        with autocast():
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item() * imgs.size(0)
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

# ===================== 6. 主执行流程 =====================

best_acc = 0.0
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
log_file = os.path.join(OUTPUT_DIR, "training_log.csv")

print(f"Starting training for {NUM_EPOCHS} epochs...")

with open(log_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Epoch', 'Train Loss', 'Train Acc', 'Val Loss', 'Val Acc'])

    for epoch in range(1, NUM_EPOCHS + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, optimizer, scaler)
        v_loss, v_acc = evaluate(model, val_loader)
        
        scheduler.step()
        
        # 记录
        history['train_loss'].append(t_loss)
        history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss)
        history['val_acc'].append(v_acc)
        
        writer.writerow([epoch, t_loss, t_acc, v_loss, v_acc])
        print(f"[Ep {epoch:02d}] T_Loss: {t_loss:.4f} T_Acc: {t_acc:.4f} | V_Loss: {v_loss:.4f} V_Acc: {v_acc:.4f}")
        
        # 保存最佳模型
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))
            print(f"  >>> Best model saved! (Acc: {best_acc:.4f})")

print("Training finished.")

# ===================== 7. 测试 & 绘图 =====================

# 加载最佳权重
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_model.pth")))
test_loss, test_acc = evaluate(model, test_loader)
print(f"\nFinal Test Set Result -> Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")

# 保存最终结果文本
with open(os.path.join(OUTPUT_DIR, "final_result.txt"), "w") as f:
    f.write(f"Best Val Acc: {best_acc:.4f}\n")
    f.write(f"Test Acc: {test_acc:.4f}\n")

# 绘制曲线
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train')
plt.plot(history['val_loss'], label='Val')
plt.title('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history['train_acc'], label='Train')
plt.plot(history['val_acc'], label='Val')
plt.title('Accuracy')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "learning_curves.png"))
print(f"All artifacts saved to {OUTPUT_DIR}")