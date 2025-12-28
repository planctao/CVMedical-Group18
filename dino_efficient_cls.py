#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import random
import csv
from collections import Counter

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# 引入混合精度训练
from torch.cuda.amp import autocast, GradScaler

# 引入 LoRA 库
try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    raise ImportError("请先安装 peft 库: pip install peft")

import matplotlib.pyplot as plt

# ===================== 🔴 路径配置 (请修改这里) =====================

DATA_ROOT = "/root/organizedimages"
OUTPUT_DIR = "/root/MedicalCV/exp/dino_cls_fusion" # 修改输出目录名以区分

DINO_REPO_PATH = "/root/dinov2"
DINO_WEIGHTS_PATH = "/root/dinov2_vitb14_pretrain.pth"

# ===================== 训练参数配置 =====================

BATCH_SIZE = 16  
NUM_EPOCHS = 40
LR = 2e-4             # 初始学习率略微调低，配合 warm up 效果更好(这里用 Cosine)
WEIGHT_DECAY = 0.01   # 【抗过拟合】大幅增加 Weight Decay (原 1e-4 -> 0.01)
IMG_SIZE = 224
VAL_SPLIT = 0.1
TEST_SPLIT = 0.2
RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===================== 固定随机种子 =====================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ===================== Dataset (带容错) =====================

class SafeImageDataset(Dataset):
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
            print(f"Warning: Error loading {path}: {e}")
            img = self.fallback_img
        
        if self.transform is not None:
            img = self.transform(img)
        return img, label

# ===================== 数据准备与增强 =====================

base_dataset = ImageFolder(DATA_ROOT)
class_names = base_dataset.classes
image_paths = [s[0] for s in base_dataset.samples]
labels      = [s[1] for s in base_dataset.samples]
num_classes = len(class_names)

indices = np.arange(len(labels))
trainval_idx, test_idx, trainval_y, test_y = train_test_split(
    indices, labels, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=labels
)
val_rel = VAL_SPLIT / (1.0 - TEST_SPLIT)
train_idx, val_idx, train_y, val_y = train_test_split(
    trainval_idx, trainval_y, test_size=val_rel, random_state=RANDOM_SEED, stratify=trainval_y
)

train_paths = [image_paths[i] for i in train_idx]
val_paths   = [image_paths[i] for i in val_idx]
test_paths  = [image_paths[i] for i in test_idx]

# 计算类别权重
train_label_counter = Counter(train_y)
class_counts = np.array([train_label_counter[i] for i in range(num_classes)], dtype=np.float32)
class_weights = 1.0 / np.log1p(class_counts)
class_weights = class_weights / class_weights.mean()
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

# 【抗过拟合策略 1】: 增强的数据增强
train_transform = T.Compose([
    T.Resize((256, 256)),
    T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)), # 扩大裁剪范围
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(30),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    T.ToTensor(),
    T.Normalize(mean, std),
    # [新增] 随机擦除：强迫模型关注局部特征，而非死记硬背
    T.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0)
])

val_test_transform = T.Compose([
    T.Resize((256, 256)),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(mean, std),
])

train_loader = DataLoader(SafeImageDataset(train_paths, train_y, transform=train_transform), 
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader   = DataLoader(SafeImageDataset(val_paths, val_y, transform=val_test_transform),   
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(SafeImageDataset(test_paths, test_y, transform=val_test_transform),  
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# ===================== 核心模型: CLS Token Fusion =====================

class HybridDinoEffNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        
        # --- 1. EfficientNet-B0 ---
        print("Loading EfficientNet-B0...")
        self.effnet = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.effnet_dim = 1280
        # 将 classifier 替换为 Identity，直接输出 Global Avg Pooling 后的特征
        self.effnet.classifier = nn.Identity()

        # --- 2. DINOv2 (LoRA) ---
        print(f"Loading DINOv2 from local: {DINO_REPO_PATH}...")
        try:
            self.base_dino = torch.hub.load(DINO_REPO_PATH, 'dinov2_vitb14', source='local', pretrained=False)
        except Exception as e:
            raise RuntimeError(f"加载本地 DINO 代码库失败: {e}")

        if os.path.exists(DINO_WEIGHTS_PATH):
            state_dict = torch.load(DINO_WEIGHTS_PATH, map_location='cpu')
            self.base_dino.load_state_dict(state_dict)
            print("DINOv2 weights loaded.")
        else:
            raise FileNotFoundError(f"找不到权重: {DINO_WEIGHTS_PATH}")

        # LoRA 配置
        peft_config = LoraConfig(
            r=16,                   
            lora_alpha=16,          
            target_modules=["qkv"], 
            lora_dropout=0.1,
            bias="none",
        )
        self.dino = get_peft_model(self.base_dino, peft_config)
        self.dino_dim = 768 # ViT-B CLS token dimension
        
        # --- 3. Fusion Head ---
        combined_dim = self.effnet_dim + self.dino_dim # 1280 + 768 = 2048
        
        # 【抗过拟合策略 2】: 更强的 Dropout
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5), # 提升至 0.5
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # 1. EfficientNet 特征 [B, 1280]
        feat_eff = self.effnet(x)
        
        # 2. DINO CLS Token 特征 [B, 768]
        # 注意：这里我们调用 forward_features 来获取详细的特征字典
        dino_outputs = self.dino.forward_features(x)
        
        # 提取 'x_norm_clstoken'，这是经过 LayerNorm 的 CLS token，最适合做分类
        feat_dino = dino_outputs['x_norm_clstoken']
        
        # 3. 拼接
        combined = torch.cat((feat_eff, feat_dino), dim=1) # [B, 2048]
        
        # 4. 分类
        logits = self.classifier(combined)
        return logits

# 初始化模型
try:
    print("Initializing Hybrid Model...")
    model = HybridDinoEffNet(num_classes=num_classes).to(device)
except Exception as e:
    print(f"\n[错误] 模型初始化失败: {e}")
    exit(1)

# ===================== 优化器与损失函数 =====================

# 【抗过拟合策略 3】: Label Smoothing
# 防止模型对预测结果过度自信 (Output probability -> 1.0)
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.1)

# 【抗过拟合策略 4】: 收集参数并设置 Weight Decay
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
scaler = GradScaler()

print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params)}")

# ===================== 训练循环 =====================

def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        with autocast():
            outputs = model(imgs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total

@torch.no_grad()
def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(imgs)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total

# ===================== 主执行逻辑 =====================

train_losses, val_losses = [], []
train_accs,   val_accs   = [], []
best_val_acc = 0.0
best_state_dict = None

log_path = os.path.join(OUTPUT_DIR, "train_log.csv")
print(f"Starting training on {device}...")

with open(log_path, "w", newline="") as f_log:
    writer = csv.writer(f_log)
    writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_acc     = eval_one_epoch(model, val_loader, criterion, device)

        if scheduler is not None:
            scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc])

        print(f"[Epoch {epoch:02d}] Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state_dict = model.state_dict()
            torch.save(best_state_dict, os.path.join(OUTPUT_DIR, "best_model.pth"))

print(f"Training Done. Best Val Acc: {best_val_acc:.4f}")

# ===================== 结果评估 =====================

if best_state_dict:
    model.load_state_dict(best_state_dict)

test_loss, test_acc = eval_one_epoch(model, test_loader, criterion, device)
print(f"\nFinal Test Set Result -> Loss: {test_loss:.4f}, Acc: {test_acc:.4f}")

# 保存曲线图
epochs_range = range(1, NUM_EPOCHS + 1)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, train_losses, label="Train")
plt.plot(epochs_range, val_losses, label="Val")
plt.title("Loss (with Label Smoothing)")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs_range, train_accs, label="Train")
plt.plot(epochs_range, val_accs, label="Val")
plt.title("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "curves.png"))
print(f"All results saved in {OUTPUT_DIR}")