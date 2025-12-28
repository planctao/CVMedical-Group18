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
OUTPUT_DIR = "/root/MedicalCV/exp/dino_finetune"

DINO_REPO_PATH = "/root/dinov2"
DINO_WEIGHTS_PATH = "/root/dinov2_vitb14_pretrain.pth"

# ===================== 训练参数配置 =====================

# 显存警告：开启 LoRA 后，显存占用会比冻结模式略高。
# 如果 2080Ti 报错 OOM，请将 Batch Size 降为 8 或 12。
BATCH_SIZE = 16  
NUM_EPOCHS = 40
LR = 3e-4        # LoRA 通常可以使用比全量微调稍大的学习率
WEIGHT_DECAY = 1e-4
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

# ===================== Dataset & DataLoader (保持不变) =====================

class SimpleImageDataset(Dataset):
    def __init__(self, img_paths, labels, transform=None):
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = self.img_paths[idx]
        label = self.labels[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            img = Image.new('RGB', (224, 224))
        
        if self.transform is not None:
            img = self.transform(img)
        return img, label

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

train_label_counter = Counter(train_y)
class_counts = np.array([train_label_counter[i] for i in range(num_classes)], dtype=np.float32)
class_weights = 1.0 / np.log1p(class_counts)
class_weights = class_weights / class_weights.mean()
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

train_transform = T.Compose([
    T.Resize((256, 256)),
    T.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(30),
    T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    T.ToTensor(),
    T.Normalize(mean, std),
])

val_test_transform = T.Compose([
    T.Resize((256, 256)),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(mean, std),
])

train_loader = DataLoader(SimpleImageDataset(train_paths, train_y, transform=train_transform), 
                          batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader   = DataLoader(SimpleImageDataset(val_paths, val_y, transform=val_test_transform),   
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(SimpleImageDataset(test_paths, test_y, transform=val_test_transform),  
                          batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# ===================== 核心：混合模型 (LoRA 版) =====================

class HybridDinoEffNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        
        # --- 1. EfficientNet-B0 (全量微调) ---
        print("Loading EfficientNet-B0...")
        self.effnet = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.effnet_dim = 1280
        self.effnet.classifier = nn.Identity()

        # --- 2. DINOv2 (本地加载 + LoRA) ---
        print(f"Loading DINOv2 from local: {DINO_REPO_PATH}...")
        try:
            # 加载基础模型结构
            self.base_dino = torch.hub.load(DINO_REPO_PATH, 'dinov2_vitb14', source='local', pretrained=False)
        except Exception as e:
            raise RuntimeError(f"加载本地 DINO 代码库失败: {e}")

        # 加载权重
        if os.path.exists(DINO_WEIGHTS_PATH):
            state_dict = torch.load(DINO_WEIGHTS_PATH, map_location='cpu')
            self.base_dino.load_state_dict(state_dict)
            print("DINOv2 weights loaded.")
        else:
            raise FileNotFoundError(f"找不到权重: {DINO_WEIGHTS_PATH}")

        # === 重点：配置 LoRA ===
        # DINOv2 的 Attention 模块通常包含 "qkv" 线性层，这是 LoRA 注入的最佳位置
        peft_config = LoraConfig(
            r=16,                   # LoRA rank (秩)，越大参数越多但拟合越强，一般 8 或 16
            lora_alpha=16,          # 缩放系数
            target_modules=["qkv"], # DINO ViT 的关键注意力层名称匹配字符串
            lora_dropout=0.1,
            bias="none",
        )
        
        # 使用 get_peft_model 包装 DINO
        # 这会自动冻结原参数，只训练 LoRA 参数
        self.dino = get_peft_model(self.base_dino, peft_config)
        print("✅ DINOv2 LoRA applied.")
        self.dino.print_trainable_parameters() # 打印一下到底有多少参数需要训练

        self.dino_dim = 768
        
        # --- 3. Fusion Classifier ---
        combined_dim = self.effnet_dim + self.dino_dim
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # 1. EfficientNet 特征 (Trainable)
        feat_eff = self.effnet(x)
        
        # 2. DINO LoRA 特征 (Trainable LoRA layers only)
        # 注意：这里不再需要 torch.no_grad()，因为我们要训练 LoRA 部分
        # DINOv2 输出通常是 tensor，peft 包装后输出逻辑不变
        feat_dino = self.dino(x) 
        
        # 3. 拼接
        combined = torch.cat((feat_eff, feat_dino), dim=1)
        
        # 4. 分类
        logits = self.classifier(combined)
        return logits

# 初始化模型
try:
    model = HybridDinoEffNet(num_classes=num_classes).to(device)
except Exception as e:
    print(f"\n[错误] 模型初始化失败: {e}")
    exit(1)

# ===================== 优化器设置 =====================

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

# 关键：我们需要收集所有 requires_grad=True 的参数
# 这包括：EfficientNet 所有参数、MLP 所有参数、以及 DINO 中的 LoRA 参数
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
scaler = GradScaler()

print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params)}")

# ===================== 训练循环函数 (保持 AMP) =====================

def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train() # 这里开启 Train 模式，peft 会自动处理 LoRA 层的行为
    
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

# ===================== 主程序 =====================

train_losses, val_losses = [], []
train_accs,   val_accs   = [], []
best_val_acc = 0.0
best_state_dict = None

log_path = os.path.join(OUTPUT_DIR, "train_log.csv")
print(f"Starting LoRA Hybrid training on {device}...")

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
            # 保存时，peft 可能会改变 state_dict 的结构，这里简单地保存整个 model state
            best_state_dict = model.state_dict()
            torch.save(best_state_dict, os.path.join(OUTPUT_DIR, "best_model_lora.pth"))

print(f"Training Done. Best Val Acc: {best_val_acc:.4f}")

# ===================== 测试 & 绘图 =====================

if best_state_dict:
    model.load_state_dict(best_state_dict)

test_loss, test_acc = eval_one_epoch(model, test_loader, criterion, device)
print(f"Test Result -> Loss: {test_loss:.4f}, Acc: {test_acc:.4f}")

epochs_range = range(1, NUM_EPOCHS + 1)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, train_losses, label="Train")
plt.plot(epochs_range, val_losses, label="Val")
plt.title("Loss (LoRA)")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(epochs_range, train_accs, label="Train")
plt.plot(epochs_range, val_accs, label="Val")
plt.title("Accuracy (LoRA)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "curves_lora.png"))