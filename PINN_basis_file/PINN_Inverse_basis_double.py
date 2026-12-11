import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.autograd import grad
from torch.utils.data import DataLoader, TensorDataset
import PINN_Model_double as net_model
import numpy as np

def main():
    # ***************加载训练数据**************
    data = np.load('labels.npy', allow_pickle=True).item()
    t_train = data['time']
    x_train = data['x']
    # 获取 x_train 的样本数
    num_x = x_train.shape[0]

    # 确定要选择的观测值数量，这里是总数的 30%
    num_obs_train = int(num_x * 0.3)

    # 随机选择观测值的索引，不放回
    id_obs = np.random.choice(num_x, num_obs_train, replace=False)

    # 根据随机选择的索引获取 x_train 和 t_train 的观测值
    x_obs = x_train[id_obs]
    t_obs = t_train[id_obs]
    t_obs = t_obs.reshape((len(t_obs), 1))
    t_train = t_train.reshape((len(t_train), 1))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    layers =[1,50,50,50,50,3]
    layers2 = [1, 50, 50, 50,50, 3]
    # 设置训练参数的上下边界
    min_values = np.array([5.0, 10.0, 1.0])
    max_values = np.array([20.0, 20.0, 20.0])

    net=net_model.PINN_Model(x_train, t_train,x_obs,t_obs,np.array([-8.0,7.0,27.0]),np.array([0.0]),device,layers, layers2,min_values,max_values,10000)
    net.train()






if __name__ == '__main__':
     main()