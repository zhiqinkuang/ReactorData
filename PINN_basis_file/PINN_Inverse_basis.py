import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.autograd import grad

def main():
    # ***************加载训练数据**************
    data = np.load('labels.npy', allow_pickle=True).item()
    # 分别赋值给对应变量
    t_train = data['time']
    x_train = data['x']
    # 变为张量
    x_train = torch.from_numpy(x_train).float()
    t_train = torch.from_numpy(t_train).float()
    # 变为变量
    x_train.requires_grad_(True)
    t_train.requires_grad_(True)

    #定义设备
    # 检查是否有GPU设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')




if __name__ == '__main__':
     main()