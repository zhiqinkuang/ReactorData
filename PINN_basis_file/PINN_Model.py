import torch
import torch.nn as nn
import time
import numpy as np
from collections import OrderedDict
from torch.utils.data import DataLoader, TensorDataset,Dataset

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
    def __init__(self, input_x, input_t,x_i,t_i,params,device,layers):
        # 变为张量
        self.x_train = torch.from_numpy(input_x).float().requires_grad_(True).to(device)
        self.t_train = torch.from_numpy(input_t/100).float().requires_grad_(True).to(device)
        self.x_i = torch.from_numpy(x_i).float().requires_grad_(True).to(device)
        self.t_i = torch.from_numpy(t_i).float().requires_grad_(True).to(device)
        self.params = nn.Parameter(torch.from_numpy(params).float().requires_grad_(True).to(device))
        self.dnn = DNN(layers).to(device)
        self.dnn.register_parameter('params',self.params)
        self.loss_method = nn.MSELoss(reduction='mean')
        self.optimizer = torch.optim.Adam(self.dnn.parameters(),lr=0.0001)
        self.dnn.xavier_init()
        # 创建 TensorDataset 和 DataLoader
        dataset = CustomDataset(self.t_train, self.x_train)
        self.train_loader = DataLoader(dataset=dataset, batch_size=20, shuffle=False)



    def net_y(self,t):
        y= self.dnn(t)
        return y

    def loss_init(self):
        y =self.net_y(self.t_i)
        y1, y2, y3 = y[0], y[1], y[2]
        l1, l2, l3 = self.x_i[0], self.x_i[1], self.x_i[2]
        init_loss = (l1 - y1)**2+(l2 - y2)**2+(l3 - y3)**2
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

        fit1=dy1_x - C1 * (y2 - y1)
        fit2=dy2_x - y1 * (C2 - y3) + y2
        fit3=dy3_x - y1 * y2 + C3 * y3

        return fit1**2 + fit2**2 + fit3**2


    def loss_func(self,t,labels):
        y =self.net_y(t)
        y1, y2, y3 = y[:, 0:1], y[:, 1:2], y[:, 2:]
        l1, l2, l3 =labels[:, 0:1], labels[:, 1:2], labels[:, 2:]
        params = self.params
        ode_loss = torch.mean(self.Lorenz_system(t, y, params))
        obs_loss = torch.mean((l1 - y1)**2+(l2 - y2)**2+(l3 - y3)**2)
        init_loss =torch.mean(self.loss_init())
        return ode_loss.sum()+obs_loss.sum()+init_loss.sum()

    def train(self):
        model = self.dnn
        model.xavier_init()
        num_epochs = 10000
        start_time = time.time()
        for epoch in range(num_epochs):
            for batch_idx, (inputs, labels) in enumerate(self.train_loader):
                # 前向传播
                inputs = inputs.unsqueeze(1)
                loss = self.loss_func(inputs,labels)
                # 反向传播和优化
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            if (epoch + 1) % 100 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')
        end_time = time.time()  # 记录训练结束时间
        print("训练完成")
        print("训练时间：{:.2f}秒".format(end_time - start_time))
        print("最终params",self.params)



















