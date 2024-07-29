import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.autograd import grad
from torch.utils.data import DataLoader, TensorDataset
import PINN_Model as net_model
import numpy as np

def main():
    # ***************加载训练数据**************
    data = np.load('labels.npy', allow_pickle=True).item()
    # 分别赋值给对应变量
    t_train = data['time']
    x_train = data['x']
    # 变为张量
    #定义设备
    # 检查是否有GPU设备

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    layers =[1,40,40,40,3]

    net=net_model.PINN_Model(x_train, t_train,np.array([-8.0,7.0,27.0]),np.array([0.0]),np.array([1.0,1.0,1.0]),device,layers)
    net.train()






if __name__ == '__main__':
     main()