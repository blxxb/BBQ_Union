#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用 PyTorch 搭建最简单 MLP（单隐藏层）做 MNIST 手写数字识别
作者：你
环境：PyTorch ≥1.10，torchvision，matplotlib
运行：
    python mnist_mlp_detailed.py
会在当前目录下产生：
    ./data/       -> 自动下载的 MNIST 数据集
    model_mlp.pth -> 训练完成后保存的权重
"""

# -------------------- 1. 基础 import --------------------
import torch
import torch.nn as nn          # 神经网络层
import torch.nn.functional as F  # 激活/损失/池化等函数
import torch.optim as optim    # 优化器
import torchvision             # 官方计算机视觉工具箱（数据集+常用视觉变换）
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# -------------------- 2. 训练超参数 --------------------
BATCH_SIZE  = 64          # 小批量大小
NUM_EPOCHS  = 5           # 把整个训练集扫几遍（CPU 演示，设小一点）
LR          = 0.01        # 学习率
INPUT_SIZE  = 28 * 28     # 每张图展平后的长度
HIDDEN_SIZE = 512         # 隐藏层神经元个数
NUM_CLASSES = 10          # 10 类数字
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# -------------------- 3. 数据载入与预处理 --------------------
# MNIST 官方提供 torchvision.datasets.MNIST
# 第一次运行会自动下载到 ./data/ 目录，约 11 MB
# transform = 把原始 PIL 图像 → Tensor → 标准化
#   ToTensor()        : 像素值 0~255 → 0~1 的 float32
#   Normalize(mean,std): 减均值除标准差，加速收敛
#   这里给出的 (0.1307,) (0.3081,) 是 MNIST 官方统计值

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = torchvision.datasets.MNIST(
    root='./data/',
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.MNIST(
    root='./data/',
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,       # 训练集每个 epoch 打乱顺序
    num_workers=0       # Windows 下用 0 避免多进程报错
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# -------------------- 4. 随手抓 1 个 batch 看看长啥样 --------------------
examples = enumerate(test_loader)
batch_idx, (example_data, example_targets) = next(examples)
print("Example batch shape:", example_data.shape)  # [64, 1, 28, 28]

plt.figure(figsize=(12, 4))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(example_data[i][0], cmap='gray')
    plt.title(example_targets[i].item())
    plt.axis('off')
plt.suptitle("Raw MNIST samples")
plt.show()

# -------------------- 5. 定义 MLP 网络 ------------------------
class MLP(nn.Module):
    """
    最简单的多层感知机：
    输入 (N, 784)
    → FC1 (784→512) + ReLU
    → FC2 (512→10)
    → LogSoftmax 得到 10 类对数概率
    """
    def __init__(self, input_size=784, hidden_size=512, num_classes=10):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x 初始形状 [N, 1, 28, 28]
        x = x.view(x.size(0), -1)      # 展平 → [N, 784]
        x = F.relu(self.fc1(x))        # 隐藏层 + 激活
        x = self.fc2(x)
        return F.log_softmax(x, dim=1) # 对数概率，方便后面 NLLLoss

model = MLP(INPUT_SIZE, HIDDEN_SIZE, NUM_CLASSES).to(DEVICE)
print(model)

# -------------------- 6. 损失函数 & 优化器 --------------------
criterion = nn.NLLLoss()  # 配合 log_softmax 的负对数似然损失
optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9)

# -------------------- 7. 训练 / 测试 函数 --------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()  # 关键！打开 dropout/batchnorm 训练模式
    running_loss = 0.0
    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()            # 1. 清空过往梯度
        output = model(data)             # 2. 前向
        loss = criterion(output, target) # 3. 计算损失
        loss.backward()                  # 4. 反向
        optimizer.step()                 # 5. 更新权重

        running_loss += loss.item()
        if batch_idx % 100 == 0:
            print(f"  Batch {batch_idx:3d}/{len(loader)} "
                  f"Loss: {loss.item():.4f}")
    return running_loss / len(loader)

def test_one_epoch(model, loader, criterion, device):
    model.eval()  # 关键！关闭 dropout，用整体 BN 均值方差
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(loader.dataset)
    accuracy = 100. * correct / len(loader.dataset)
    return test_loss, accuracy

# -------------------- 8. 正式训练 --------------------
train_loss_hist, test_loss_hist, test_acc_hist = [], [], []

for epoch in range(1, NUM_EPOCHS + 1):
    print(f"\n===== Epoch {epoch}/{NUM_EPOCHS} =====")
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
    test_loss, test_acc = test_one_epoch(model, test_loader, criterion, DEVICE)

    train_loss_hist.append(train_loss)
    test_loss_hist.append(test_loss)
    test_acc_hist.append(test_acc)

    print(f"Train Loss: {train_loss:.4f}  "
          f"Test Loss: {test_loss:.4f}  "
          f"Test Acc:  {test_acc:.2f}%")

# -------------------- 9. 画曲线 --------------------
plt.figure(figsize=(8, 4))
plt.plot(range(1, NUM_EPOCHS + 1), train_loss_hist, label='Train loss')
plt.plot(range(1, NUM_EPOCHS + 1), test_loss_hist, label='Test loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Loss Curve")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(range(1, NUM_EPOCHS + 1), test_acc_hist, marker='o', color='green')
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Test Accuracy")
plt.grid(True)
plt.show()

# -------------------- 10. 保存 / 加载 权重 --------------------
torch.save(model.state_dict(), "model_mlp.pth")
print("Model saved to model_mlp.pth")

# 演示加载
new_model = MLP(INPUT_SIZE, HIDDEN_SIZE, NUM_CLASSES).to(DEVICE)
new_model.load_state_dict(torch.load("model_mlp.pth", map_location=DEVICE))
new_model.eval()

# -------------------- 11. 拿一张图现场预测 --------------------
for i in range(10):
    sample_img, sample_label = test_dataset[i]  # 取第 0 张
    sample_img_batch = sample_img.unsqueeze(i).to(DEVICE)  # 加 batch 维
    with torch.no_grad():
        log_probs = new_model(sample_img_batch)
        pred = log_probs.argmax(dim=1).item()

    plt.imshow(sample_img[i], cmap='gray')
    plt.title(f"True: {sample_label}  Pred: {pred}")
    plt.axis('off')
    plt.show()