import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.autograd import grad

# 定义PINN模型
class PINN_Model(nn.Module):
    def __init__(self, input_size, output_size, hidden_size=40, num_layers=2, activation=nn.GELU()):
        super(PINN_Model, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.activation = activation

        # 定义输入层
        self.input_layer = nn.Linear(self.input_size, self.hidden_size)

        # 定义隐藏层
        self.hidden_layers = nn.ModuleList([nn.Linear(self.hidden_size, self.hidden_size)
                                             for _ in range(self.num_layers)])

        # 定义输出层
        self.output_layer = nn.Linear(self.hidden_size, self.output_size)

    def xavier_init(self):
        # 使用Xavier初始化网络权重
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def constant_init(self, val):
        # 使用常数初始化网络权重和偏置
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.constant_(m.weight, val)
                nn.init.constant_(m.bias, val)

    def forward(self, x):
        x = self.activation(self.input_layer(x))
        for hidden_layer in self.hidden_layers:
            x = self.activation(hidden_layer(x))
        x = self.output_layer(x)
        return x

# 准备数据
def generate_lorenz_data(sigma, rho, beta, num_samples=1000, dt=0.01):
    data = np.zeros((num_samples, 3))
    data[0] = np.random.rand(3)  # 初始化初始条件
    for i in range(1, num_samples):
        x, y, z = data[i-1]
        data[i, 0] = x + sigma * (y - x) * dt
        data[i, 1] = y + (x * (rho - z) - y) * dt
        data[i, 2] = z + (x * y - beta * z) * dt
    return data

true_sigma = 10.0
true_rho = 28.0
true_beta = 8.0 / 3.0

data = generate_lorenz_data(true_sigma, true_rho, true_beta)
time = np.arange(data.shape[0]) * 0.01

# 将数据转换为PyTorch张量
data = torch.tensor(data, dtype=torch.float32)
time = torch.tensor(time, dtype=torch.float32).unsqueeze(1)
time.requires_grad = True  # 确保时间张量需要梯度

# 定义可训练的参数 sigma, rho, beta
sigma = torch.tensor([1.0], requires_grad=True, dtype=torch.float32)
rho = torch.tensor([1.0], requires_grad=True, dtype=torch.float32)
beta = torch.tensor([1.0], requires_grad=True, dtype=torch.float32)

# 定义损失函数
def loss_fn(model, time, data, sigma, rho, beta):
    pred = model(time)
    x, y, z = pred[:, 0], pred[:, 1], pred[:, 2]

    # 计算预测值对时间的导数
    x_t = grad(x, time, grad_outputs=torch.ones_like(x), create_graph=True)[0]
    y_t = grad(y, time, grad_outputs=torch.ones_like(y), create_graph=True)[0]
    z_t = grad(z, time, grad_outputs=torch.ones_like(z), create_graph=True)[0]

    # 计算Lorenz方程的残差
    loss_x = x_t - sigma * (y - x)
    loss_y = y_t - (x * (rho - z) - y)
    loss_z = z_t - (x * y - beta * z)

    loss = torch.mean(loss_x**2 + loss_y**2 + loss_z**2)
    return loss

# 初始化PINN模型
input_size = 1
output_size = 3
model = PINN_Model(input_size, output_size)
model.xavier_init()

# 定义优化器
optimizer = torch.optim.Adam(list(model.parameters()) + [sigma, rho, beta], lr=0.001)

# 训练模型
num_epochs = 5000
for epoch in range(num_epochs):
    optimizer.zero_grad()
    loss = loss_fn(model, time, data, sigma, rho, beta)
    loss.backward()
    optimizer.step()

    if epoch % 500 == 0:
        print(f'Epoch {epoch}: Loss = {loss.item()}, sigma = {sigma.item()}, rho = {rho.item()}, beta = {beta.item()}')

# 测试模型
model.eval()
with torch.no_grad():
    pred = model(time).numpy()

# 绘制结果
plt.figure(figsize=(12, 6))
plt.subplot(3, 1, 1)
plt.plot(time.numpy(), data[:, 0], label='True x')
plt.plot(time.numpy(), pred[:, 0], label='Pred x', linestyle='dashed')
plt.legend()

plt.subplot(3, 1, 2)
plt.plot(time.numpy(), data[:, 1], label='True y')
plt.plot(time.numpy(), pred[:, 1], label='Pred y', linestyle='dashed')
plt.legend()

plt.subplot(3, 1, 3)
plt.plot(time.numpy(), data[:, 2], label='True z')
plt.plot(time.numpy(), pred[:, 2], label='Pred z', linestyle='dashed')
plt.legend()

plt.show()
