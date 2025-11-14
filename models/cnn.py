import torch.nn as nn

class CNN(nn.Module):
    """卷积神经网络模型"""

    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        # 第一次卷积：输入通道1（灰度图）→输出通道32，卷积核3×3，边缘填充1像素
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # 第二次卷积：32通道→64通道，同样3×3核+填充
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 最大池化：2×2窗口，步长2，宽高减半
        self.pool = nn.MaxPool2d(2, 2)
        # Dropout层：训练时随机“丢弃”部分神经元，防止过拟合
        self.dropout1 = nn.Dropout(0.25)   # 第一个丢弃率25%
        self.dropout2 = nn.Dropout(0.5)    # 第二个丢弃率50%
        # 全连接层：将卷积特征展平后映射到128维向量
        # 64通道×7×7像素 = 3136输入特征
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        # 输出层：128维→num_classes维（默认10类）
        self.fc2 = nn.Linear(128, num_classes)
        # ReLU激活函数：负数置0，保持非线性
        self.relu = nn.ReLU()

    def forward(self, x):
        # 卷积层1：28×28→28×28（填充保持尺寸）
        x = self.relu(self.conv1(x))
        # 池化：28×28→14×14
        x = self.pool(x)

        # 卷积层2：14×14→14×14
        x = self.relu(self.conv2(x))
        # 池化：14×14→7×7
        x = self.pool(x)

        # 展平：把(batch, 64, 7, 7)拉成(batch, 3136)
        x = x.view(x.size(0), -1)

        # 全连接阶段
        x = self.dropout1(x)      # 随机丢弃25%
        x = self.relu(self.fc1(x))  # 全连接+ReLU
        x = self.dropout2(x)      # 再丢弃50%
        x = self.fc2(x)           # 输出logits（无softmax）

        return x

