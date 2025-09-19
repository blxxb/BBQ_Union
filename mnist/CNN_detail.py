#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用 PyTorch 手写数字 MNIST 入门教程（超详细中文注释版）
作者：你
环境：PyTorch ≥1.10，torchvision，matplotlib
运行：
    python mnist_tutorial_detailed.py
会在当前目录下产生：
    ./data/       -> 自动下载的 MNIST 数据集
    model.pth     -> 训练过程中不断覆盖保存的权重
    optimizer.pth -> 优化器状态（可继续训练）
"""

# -------------------- 1. 基础 import --------------------
import torch                 # 张量库，类似 NumPy 但带自动求导
import torchvision           # 官方计算机视觉工具箱（数据集+常用视觉变换）
from torch.utils.data import DataLoader  # 小批量数据加载器
import torch.nn as nn        # 神经网络层
import torch.nn.functional as F          # 激活/损失/池化等函数（无状态）
import torch.optim as optim  # 优化器（SGD、Adam…）
import matplotlib.pyplot as plt            # 画图看样本/曲线

# -------------------- 2. 训练超参数 --------------------
n_epochs = 3                # 把整个训练集扫几遍
batch_size_train = 64       # 训练时每个小批量 64 张图
batch_size_test = 1000      # 测试时 1000 张图一起算，加快验证
learning_rate = 0.01        # SGD 学习率
momentum = 0.5              # SGD 的动量系数
log_interval = 10           # 每 10 个 batch 打印一次日志
random_seed = 1             # 固定随机种子，保证结果可复现
torch.manual_seed(random_seed)

# -------------------- 3. 数据载入与预处理 --------------------
# MNIST 官方提供 torchvision.datasets.MNIST
# 第一次运行会自动下载到 ./data/ 目录，约 11 MB
# transform = 把原始 PIL 图像 → Tensor → 标准化
#   ToTensor()        : 像素值 0~255 → 0~1 的 float32
#   Normalize(mean,std): 减均值除标准差，加速收敛
#   这里给出的 (0.1307,) (0.3081,) 是 MNIST 官方统计值

train_loader = DataLoader(
    torchvision.datasets.MNIST(
        root='./data/',
        train=True,                       # 训练集 60 000 张
        download=True,
        transform=torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.1307,), (0.3081,))
        ])),
    batch_size=batch_size_train,
    shuffle=True)                        # 每个 epoch 打乱顺序

test_loader = DataLoader(
    torchvision.datasets.MNIST(
        root='./data/',
        train=False,                      # 测试集 10 000 张
        download=True,
        transform=torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.1307,), (0.3081,))
        ])),
    batch_size=batch_size_test,
    shuffle=True)

# -------------------- 4. 随手抓 1 个 batch 看看长啥样 --------------------
# enumerate(test_loader) 返回 (batch_idx, (data, target))
# 这里只拿第 1 个 batch（1000 张）做可视化
examples = enumerate(test_loader)
batch_idx, (example_data, example_targets) = next(examples)
# example_data.shape  -> torch.Size([1000, 1, 28, 28])
# example_targets     -> tensor([7, 2, 1, ..., 4]) 长度 1000

# 画前 6 张图
fig = plt.figure()
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.tight_layout()
    # example_data[i][0] 取出第 i 张图的唯一通道，形状 28×28
    plt.imshow(example_data[i][0], cmap='gray', interpolation='none')
    plt.title("Ground Truth: {}".format(example_targets[i]))
    plt.xticks([]); plt.yticks([])
plt.show()

# -------------------- 5. 定义网络结构 --------------------
class Net(nn.Module):
    """
    极简 LeNet 风格 CNN：
    输入 (N,1,28,28)
    → Conv1 (1→10, 5×5) + ReLU + MaxPool(2)   -> (N,10,12,12)
    → Conv2 (10→20, 5×5) + Dropout2d + ReLU + MaxPool(2) -> (N,20,4,4)
    → Flatten → FC1 (320→50) + ReLU + Dropout
    → FC2 (50→10)
    → LogSoftmax 得到 10 类对数概率
    """
    def __init__(self):
        super(Net, self).__init__()
        # 卷积层
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)   # 1 通道 → 10 通道
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()               # 2D dropout：随机整通道置 0
        # 全连接层
        self.fc1 = nn.Linear(320, 50)  # 320 = 20*4*4，后面会算
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        # 第 1 个卷积块
        x = F.relu(F.max_pool2d(self.conv1(x), 2))      # kernel=2, stride=2
        # 第 2 个卷积块
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        # 展平 → (N, 320)
        x = x.view(-1, 320)
        # 第 1 个全连接
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)        # 训练时 dropout，推理时自动关闭
        # 输出层
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)                  # 对数概率，方便后面 NLLLoss

# -------------------- 6. 构造网络 + 优化器 --------------------
network = Net()
print(network)  # 可以打印看看参数量

# SGD + Momentum 是最经典的优化器
optimizer = optim.SGD(network.parameters(),
                      lr=learning_rate,
                      momentum=momentum)

# -------------------- 7. 记录训练曲线 --------------------
train_losses = []   # 每个 log_interval 记录一次 batch 损失
train_counter = []  # 记录「到当前为止看过多少张图」
test_losses = []
# test_counter 用来画红点，与 train 横坐标对齐
test_counter = [i * len(train_loader.dataset) for i in range(n_epochs + 1)]

# -------------------- 8. 训练函数 --------------------
def train(epoch):
    """
    跑完整个训练集一次（一个 epoch）
    """
    network.train()          # 关键！打开 dropout/batchnorm 训练模式
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()               # 1. 清空过往梯度
        output = network(data)              # 2. 前向
        loss = F.nll_loss(output, target)   # 3. 负对数似然损失（配合 log_softmax）
        loss.backward()                     # 4. 反向求梯度
        optimizer.step()                    # 5. 更新权重

        # 打印 & 记录
        if batch_idx % log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
            train_losses.append(loss.item())
            # 横坐标：已经见过多少张图
            train_counter.append(
                (batch_idx * 64) + ((epoch - 1) * len(train_loader.dataset)))
            # 实时保存权重（会被覆盖）
            torch.save(network.state_dict(), './model.pth')
            torch.save(optimizer.state_dict(), './optimizer.pth')

# -------------------- 9. 测试函数 --------------------
def test():
    """
    在整个测试集上评估，打印平均 loss 与准确率
    """
    network.eval()  # 关键！关闭 dropout，用整体 BN 均值方差
    test_loss = 0
    correct = 0
    with torch.no_grad():      # 推理阶段不需要求导，节省内存加速
        for data, target in test_loader:
            output = network(data)
            # 累加 batch 损失（reduction='sum'）
            test_loss += F.nll_loss(output, target, reduction='sum').item()
            # 找最大概率下标
            pred = output.argmax(dim=1, keepdim=True)  # 形状 (N,1)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)  # 平均到每张图
    test_losses.append(test_loss)
    print('\nTest set: Avg. loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))

# -------------------- 10. 正式开跑 --------------------
# 先跑一次测试看随机初始化效果
test()

# 再按 epoch 训练
for epoch in range(1, n_epochs + 1):
    train(epoch)
    test()

# -------------------- 11. 画训练曲线 --------------------
fig = plt.figure()
plt.plot(train_counter, train_losses, color='blue')
plt.scatter(test_counter, test_losses, color='red')
plt.legend(['Train Loss', 'Test Loss'], loc='upper right')
plt.xlabel('number of training examples seen')
plt.ylabel('negative log likelihood loss')
plt.show()

# -------------------- 12. 看 6 张图预测结果 --------------------
# 再抓一个 batch
examples = enumerate(test_loader)
batch_idx, (example_data, example_targets) = next(examples)
with torch.no_grad():
    output = network(example_data)          # 重新推理
fig = plt.figure()
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.tight_layout()
    plt.imshow(example_data[i][0], cmap='gray', interpolation='none')
    plt.title("Prediction: {}".format(
        output.argmax(dim=1)[i].item()))    # 取最大概率下标
    plt.xticks([]); plt.yticks([])
plt.show()