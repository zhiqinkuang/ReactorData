import torch
import torch.nn as nn
import time
import OneReactor_class as ORC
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
        self.activation = nn.Tanh                                               # Activation function for each layer
        layer_list = list()

        for i in range(self.depth - 1):
            layer_list.append(('Linear_Layer_%d'% i, nn.Linear(layers[i], layers[i + 1])))      # Linear layer
            layer_list.append(('Tanh_Layer_%d' % i, self.activation()))                         # Activation layer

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



class PINN_Model():
    def __init__(self, x_train, t_train,x_obs,t_obs,Mn_obs,Mw_obs,PR_loaded, params, device, layers,num_epochs,lb,ub):
        # 变为张量
        self.reactor = ORC.InitialReactor().reactor
        self.init_state = self.reactor.init_state
        self.num_epochs=num_epochs
        self.x_train = torch.from_numpy(input_x).float().requires_grad_(True).to(device)
        self.t_train = torch.from_numpy(input_t).float().requires_grad_(True).to(device)
        self.x_obs= torch.from_numpy(x_obs).float().requires_grad_(True).to(device)
        self.t_obs = torch.from_numpy(t_obs).float().requires_grad_(True).to(device)
        self.x_i = torch.from_numpy(x_i).float().requires_grad_(True).to(device)
        self.t_i = torch.from_numpy(t_i).float().requires_grad_(True).to(device)
        self.params = nn.Parameter(torch.from_numpy(params).float().requires_grad_(True).to(device))
        self.dnn = DNN(layers).to(device)
        self.dnn.register_parameter('params',self.params)
        self.loss_method = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.dnn.parameters(),lr=1e-3, betas = (0.9,0.99),eps = 10**-15)
        self.dnn.init_normal()

        self.lb =torch.from_numpy(lb).float()
        self.ub =torch.from_numpy(ub).float()
        # 创建 观测点的数据集
    def net_y(self,t):
        y= self.dnn(t)
        return y
    def net_y_shrik(self,y):
        y = y.view(len(y), -1)
        y = y*(self.ub-self.lb)+self.lb
        return y

    def loss_init(self):
        y = self.net_y(self.t_i)
        init_loss = self.loss_method(y, self.x_i)
        return init_loss
    def loss_obs(self,t_obs,labels_obs):
        y =self.net_y(t_obs)
        out = y.view(len(y), -1)
        obs_loss = self.loss_method(out, labels_obs)
        return obs_loss

    def ReactorOne_system(self,x, state,params):
        kp1,ktr1,kd1,ktM1= params[0:4], params[4:8], params[8:9], params[9:13]
        self.reactor.params(kp1, ktr1, kd1, ktM1)
        state_out = self.reactor.step(state)
        losses = []
        for i in range(35):
            y = state_out[:, i:i + 1]
            dy_x = torch.autograd.grad(outputs=y, inputs=x, grad_outputs=torch.ones_like(y), create_graph=True)[0]
            fit = dy_x - y
            loss = self.loss_method(fit, torch.zeros_like(fit))
            losses.append(loss)
        total_loss = sum(losses)
        return total_loss
    def loss_func(self,t,labels):
        y =self.net_y(t)
        out = y.view(len(y), -1)
        obs_loss = self.loss_method(out, labels)
        params = self.params
        ode_loss = self.ReactorOne_system(t, y, params)
        init_loss =self.loss_init()
        return (0.1*ode_loss+obs_loss)+0.01*init_loss

    def train(self):
        model = self.dnn
        model.xavier_init()
        num_epochs = self.num_epochs
        start_time = time.time()
        decay_rate=0.3
        scheduler_c = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=num_epochs, gamma=decay_rate)
        for epoch in range(num_epochs):
            loss = self.loss_func(self.t_train,self.x_train)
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
        print("最终params",self.params)



















