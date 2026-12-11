import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# 创建更多的训练数据
# 这里我们生成了一些样本，确保每个类别的样本数大致均衡
X_train = np.linspace(0.1, 0.9, 100).reshape(-1, 1)
y_train = np.zeros((100, 3))

# 为每个范围分配标签
y_train[(X_train.flatten() < 0.3), 0] = 1
y_train[(X_train.flatten() >= 0.3) & (X_train.flatten() < 0.6), 1] = 1
y_train[(X_train.flatten() >= 0.6), 2] = 1

# 将数据转换为PyTorch的tensor
X_train = torch.FloatTensor(X_train)
y_train = torch.FloatTensor(y_train)


# 定义神经网络模型
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(1, 20)  # 增加了隐藏层的神经元数量
        self.fc2 = nn.Linear(20, 3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# 实例化模型，定义损失函数和优化器
model = SimpleNN()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)  # 使用Adam优化器

# 训练模型
epochs = 2000  # 增加训练周期数
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')

# 测试模型
model.eval()
with torch.no_grad():
    # 使用训练数据进行测试
    y_pred = model(X_train)

    # 将输出转化为概率分布
    y_pred_prob = torch.softmax(y_pred, dim=1)

    # 计算预测标签
    y_pred_labels = torch.argmax(y_pred_prob, dim=1)

    # 计算真实标签
    y_true_labels = torch.argmax(y_train, dim=1)

    # 计算准确率
    accuracy = torch.sum(y_pred_labels == y_true_labels).item() / y_true_labels.size(0)
    error_rate = 1 - accuracy

    print(f'Accuracy: {accuracy:.4f}')
    print(f'Error Rate: {error_rate:.4f}')
