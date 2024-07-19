import torch
import torch.nn as nn
from collections import OrderedDict

class DNN(nn.Module):
    def __init__(self, layers):

        super(DNN, self).__init__()
        self.depth = len(layers) - 1
        self.activation = nn.GELU                                                  # Activation function for each layer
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
    def __init__(self, input_x, input_t,x_i,t_i,params_i,device,layers):
        # 变为张量
        self.x_train = torch.from_numpy(input_x).float().requires_grad_(True).to(device)
        self.t_train = torch.from_numpy(input_t).float().requires_grad_(True).to(device)
        self.x_i = torch.from_numpy(x_i).float().requires_grad_(True).to(device)
        self.t_i = torch.from_numpy(t_i).float().requires_grad_(True).to(device)
        self.params_i = torch.from_numpy(params_i).float().requires_grad_(True).to(device)
        self.dnn = DNN(layers).to(device)
        self.dnn.register_parameter('params',self.params_i)
        self.optimizer = torch.optim.Adam(self.dnn.parameters(),lr=0.001)

    def net_y(self,x,t):
        y= self.dnn(torch.cat((x,t),dim=1))
        return y
    def loss_func(self):
        params = self.params_i
        y =self.dnn(torch.cat)















