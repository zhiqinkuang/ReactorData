import torch
import torch.nn as nn
import time
import numpy as np
from collections import OrderedDict
from torch.utils.data import DataLoader, TensorDataset, Dataset


class CustomDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        return sample, label


class DNN(nn.Module):
    def __init__(self, layers):
        super(DNN, self).__init__()
        self.depth = len(layers) - 1
        self.activation = nn.Tanh  # Activation function for each layer
        layer_list = list()

        for i in range(self.depth - 1):
            layer_list.append(('Linear_Layer_%d' % i, nn.Linear(layers[i], layers[i + 1])))  # Linear layer
            layer_list.append(('Tanh_Layer_%d' % i, self.activation()))  # Activation layer

        layer_list.append(
            ('Layer_%d' % (self.depth - 1), nn.Linear(layers[-2], layers[-1])))  # Append solution layer to list
        layerDict = OrderedDict(layer_list)  # Recalls the order of entries
        self.layers = nn.Sequential(layerDict)

    def xavier_init(self):
        # 使用Xavier初始化网络权重
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def init_normal(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)

    def constant_init(self, val):
        # 使用常数初始化网络权重和偏置
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.constant_(m.weight, val)
                nn.init.constant_(m.bias, val)

    # Forward pass of the network to predict y
    def forward(self, x):
        out = self.layers(x)
        return out


class PINN_Model():
    def __init__(self, input_x, input_t, x_obs, t_obs, x_i, t_i, params, device,  num_epochs, lr, path, n):
        # 变为张量
        self.device = device
        self.num_epochs = num_epochs
        self.x_train = torch.from_numpy(input_x).float().requires_grad_(True).to(device)
        self.t_train = torch.from_numpy(input_t).float().requires_grad_(True).to(device)
        self.x_obs = torch.from_numpy(x_obs).float().requires_grad_(True).to(device)
        self.t_obs = torch.from_numpy(t_obs).float().requires_grad_(True).to(device)
        self.x_i = torch.from_numpy(x_i).float().requires_grad_(True).to(device)
        self.t_i = torch.from_numpy(t_i).float().requires_grad_(True).to(device)

        # self.params = nn.Parameter(torch.from_numpy(params).float().requires_grad_(True).to(device))

        # 加载模型
        self.dnn = torch.load(path).to(device)
        if not isinstance(self.dnn, nn.Module):
            raise TypeError("Loaded model is not an instance of nn.Module")
        self.params=self.dnn.params

        # 将 params 添加到模型中
        # self.dnn.params = self.params

        self.loss_method = nn.MSELoss()

        # 冻结前 n 层
        # layer_count = 0
        # for name, param in self.dnn.named_parameters():
        #     if layer_count < n:
        #         param.requires_grad = False
        #         layer_count += 1
        #
        #
        # # 打印模型参数的 requires_grad 状态以检查哪些层被冻结
        # for name, param in self.dnn.named_parameters():
        #     print(f'{name}: requires_grad={param.requires_grad}')

        self.optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.dnn.parameters()), lr=lr,
                                          betas=(0.9, 0.99), eps=10 ** -15)
        self.dnn.init_normal()
        # 创建观测点的数据集

    def net_y(self, t):
        y = self.dnn(t)
        return y

    def loss_init(self):
        y = self.net_y(self.t_i)
        init_loss = self.loss_method(y, self.x_i)
        return init_loss

    def Lorenz_system(self, x, y, params):
        """Lorenz system.
        dy1/dx = 10 * (y2 - y1)
        dy2/dx = y1 * (15 - y3) - y2
        dy3/dx = y1 * y2 - 8/3 * y3
        """
        y1, y2, y3 = y[:, 0:1], y[:, 1:2], y[:, 2:]
        C1, C2, C3 = params[0], params[1], params[2]
        dy1_x = torch.autograd.grad(outputs=y1, inputs=x, grad_outputs=torch.ones_like(y1), create_graph=True)[0]
        dy2_x = torch.autograd.grad(outputs=y2, inputs=x, grad_outputs=torch.ones_like(y2), create_graph=True)[0]
        dy3_x = torch.autograd.grad(outputs=y3, inputs=x, grad_outputs=torch.ones_like(y3), create_graph=True)[0]

        fit1 = dy1_x - C1 * (y2 - y1)
        fit2 = dy2_x - y1 * (C2 - y3) + y2
        fit3 = dy3_x - y1 * y2 + C3 * y3

        loss1 = self.loss_method(fit1, torch.zeros_like(fit1))
        loss2 = self.loss_method(fit2, torch.zeros_like(fit2))
        loss3 = self.loss_method(fit3, torch.zeros_like(fit3))

        return loss1 + loss2 + loss3

    def loss_func(self, t, labels):
        y = self.net_y(t)
        out = y.view(len(y), -1)
        obs_loss = self.loss_method(out, labels)
        params = self.params
        ode_loss = self.Lorenz_system(t, y, params)
        init_loss = self.loss_init()
        return (0.1 * ode_loss + obs_loss) + 0.01 * init_loss

    # 更新数据数据集和适应度进行优化
    def update_train(self, path):
        self.dnn = torch.load(path)
        if not isinstance(self.dnn, nn.Module):
            raise TypeError("Loaded model is not an instance of nn.Module")

    def train(self):
        num_epochs = self.num_epochs
        start_time = time.time()
        decay_rate = 0.3
        scheduler_c = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=num_epochs, gamma=decay_rate)
        for epoch in range(num_epochs):
            loss = self.loss_func(self.t_train, self.x_train)
            # 反向传播和优化
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            scheduler_c.step()
            if (epoch + 1) % 100 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')
        end_time = time.time()  # 记录训练结束时间
        print("训练完成")
        print("训练时间：{:.2f}秒".format(end_time - start_time))
        print("最终params", self.params)