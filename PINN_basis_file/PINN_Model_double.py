import torch
import torch.nn as nn
import time
import numpy as np
from collections import OrderedDict
from torch.utils.data import DataLoader, TensorDataset,Dataset

# 这个模型的参数使用的分开的网络进行训练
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
        self.activation = nn.GELU                                                # Activation function for each layer
        layer_list = list()

        for i in range(self.depth - 1):
            layer_list.append(('Linear_Layer_%d'% i, nn.Linear(layers[i], layers[i + 1])))      # Linear layer
            layer_list.append(('GELU_Layer_%d' % i, self.activation()))                         # Activation layer

        layer_list.append(('Layer_%d' % (self.depth - 1), nn.Linear(layers[-2], layers[-1])))   # Append solution layer to list
        layerDict = OrderedDict(layer_list)                                                     # Recalls the order of entries
        self.layers = nn.Sequential(layerDict)

    def xavier_init(self):
        # 使用Xavier初始化网络权重
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def init_normal(self):
        for m in self.modules():
            if type(m) == nn.Linear:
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

# 用于参数估计的网络
class DNN2(nn.Module):
    def __init__(self, layers):
        super(DNN2, self).__init__()
        self.depth = len(layers) - 1
        self.activation = nn.Tanh  # Activation function for hidden layers
        layer_list = list()

        # Create layers for the network
        for i in range(self.depth - 1):
            layer_list.append(('Linear_Layer_%d' % i, nn.Linear(layers[i], layers[i + 1])))  # Linear layer
            layer_list.append(('Tanh_Layer_%d' % i, self.activation()))  # Activation layer

        # Add the final linear layer
        layer_list.append(('Linear_Layer_%d' % (self.depth - 1), nn.Linear(layers[-2], layers[-1])))

        # Create the ordered dictionary of layers
        layerDict = OrderedDict(layer_list)
        self.layers = nn.Sequential(layerDict)

        # Add Sigmoid activation function for output
        self.sigmoid = nn.Sigmoid()

    def xavier_init(self):
        # Use Xavier initialization for network weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)  # Initialize biases to 0

    def init_normal(self):
        # Use Kaiming normal initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)  # Initialize biases to 0

    def constant_init(self, val):
        # Use constant initialization for weights and biases
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.constant_(m.weight, val)
                nn.init.constant_(m.bias, val)

    def forward(self, x):
        out = self.layers(x)
        out = self.sigmoid(out)  # Ensure the output is in the range [0, 1]
        return out

class PINN_Model():
    def __init__(self, input_x, input_t, x_obs, t_obs, x_i, t_i, device, layers,layers2,min_values,max_values,num_epochs):
        # 变为张量
        self.num_epochs=num_epochs
        self.x_train = torch.from_numpy(input_x).float().requires_grad_(True).to(device)
        self.t_train = torch.from_numpy(input_t).float().requires_grad_(True).to(device)
        self.x_obs= torch.from_numpy(x_obs).float().requires_grad_(True).to(device)
        self.t_obs = torch.from_numpy(t_obs).float().requires_grad_(True).to(device)
        self.x_i = torch.from_numpy(x_i).float().requires_grad_(True).to(device)
        self.t_i = torch.from_numpy(t_i).float().requires_grad_(True).to(device)
        self.min_values = torch.from_numpy(min_values).float().to(device).unsqueeze(0)
        self.max_values = torch.from_numpy(max_values).float().to(device).unsqueeze(0)
        self.dnn = DNN(layers).to(device)
        self.dnn2 = DNN2(layers2).to(device)
        self.param_history =[]
        self.loss_method = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.dnn.parameters(),lr=1e-3, betas = (0.9,0.99),eps = 10**-15)
        self.optimizer2 = torch.optim.Adam(self.dnn2.parameters(), lr=1e-3, betas=(0.9, 0.99), eps=10 ** -15)
        self.dnn.init_normal()
        self.dnn2.init_normal()
        # 创建 观测点的数据集

    def net_y(self,t):
        y= self.dnn(t)
        return y

    def net2_y(self,t):
        y = self.dnn2(t)
        out = self.min_values + (self.max_values - self.min_values) * y
        return out

    def loss_init(self):
        y = self.net_y(self.t_i)
        init_loss = self.loss_method(y, self.x_i)
        return init_loss

    def Lorenz_system(self,x, y,params):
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
    def loss_func(self,t,labels):
        y =self.net_y(t)
        params=self.net2_y(t)
        params1 = params.view(len(params), -1)
        self.param_history.append(params1.data.cpu().numpy())
        out = y.view(len(y), -1)
        obs_loss = self.loss_method(out, labels)
        ode_loss = self.Lorenz_system(t, y, params1)
        init_loss = self.loss_init()
        return (0.1*ode_loss+obs_loss)+0.01*init_loss

    def train(self):
        model = self.dnn
        model.xavier_init()
        num_epochs = self.num_epochs
        start_time = time.time()
        decay_rate = 0.3
        scheduler_c = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=num_epochs, gamma=decay_rate)
        scheduler_c2 = torch.optim.lr_scheduler.StepLR(self.optimizer2, step_size=num_epochs, gamma=decay_rate)
        for epoch in range(num_epochs):
            loss = self.loss_func(self.t_train,self.x_train)
            # 反向传播和优化
            self.optimizer.zero_grad()
            self.optimizer2.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.optimizer2.step()
            scheduler_c.step()
            scheduler_c2.step()
            if (epoch + 1) % 100 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')
        end_time = time.time()  # 记录训练结束时间
        print("训练完成")
        print("训练时间：{:.2f}秒".format(end_time - start_time))
        print("估计参数：",self.param_history[-1])




















