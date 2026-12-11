import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.autograd import grad
from torch.utils.data import DataLoader, TensorDataset
import OneReactor_PINN_model as net_model
import numpy as np

def main():
    # ***************加载训练数据**************
    data = np.load('reactor_data.npy', allow_pickle=True).item()
    time_loaded = data['time']
    Mn_loaded = data['Mn1']
    Mw_loaded = data['Mw1']
    PR_loaded = data['PR1']
    W_loaded = data['W1']
    W1_1_loaded = data['W1_1']
    W1_2_loaded = data['W1_2']
    W1_3_loaded = data['W1_3']
    W1_4_loaded = data['W1_4']
    state_loaded = data['state']

    #  ***************数据确定**************
    t_train = time_loaded
    x_train = state_loaded
    # 获取 x_train 的样本数
    num_x = x_train.shape[0]
    #
    # # 确定要选择的观测值数量，这里是总数的 60%
    num_obs_train = int(num_x * 0.3)
    #
    # # 随机选择观测值的索引，不放回
    id_obs = np.random.choice(num_x, num_obs_train, replace=False)
    #
    # # 根据随机选择的索引获取 x_train 和 t_train 的观测值
    x_obs = x_train[id_obs]
    t_obs = t_train[id_obs]
    Mn_obs = Mn_loaded[id_obs]
    Mw_obs = Mw_loaded[id_obs]
    PR_loaded = PR_loaded[id_obs]

    t_obs = t_obs.reshape((len(t_obs), 1))
    t_train = t_train.reshape((len(t_train), 1))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    layers =[1,70,70,70,70,70,35]
    lb = np.array([4e3, 1.0e4, 1.0e4, 5e3, 2.0e2, 2.0e2, 2e2, 2e1, 0.1, 1.0e1, 1e0, 1e0, 0.2])  # 下界
    ub = np.array([6e3, 2.0e4, 2.0e4, 7e3, 4e2, 4.0e2, 4e2, 4e1, 1, 2e1, 1.0e1, 5e0, 0.9])
    kp11 = 5.1e3
    kp12 = 1.1e4
    kp13 = 1.4e4
    kp14 = 6.5e3
    # 链转移因子
    ktr11 = 3.2e2
    ktr12 = 3.2e2
    ktr13 = 2.4e2
    ktr14 = 2.6e1
    ktM11 = 1.2e1
    ktM12 = 9.5e0
    ktM13 = 3.2e0
    ktM14 = 5.2e-1
    # 催化剂失活频率因子
    kd11 = 0.63
    kd12 = 0.63
    kd13 = 0.63
    kd14 = 0.63
    params=np.array([5.1e3,1.1e4, 1.4e4,6.5e3,3.2e2,3.2e2,2.4e2,2.6e1,0.63,1.2e1,9.5e0, 3.2e0, 5.2e-1])
    # 反应器1参数标准值
    # kp11 = 5.2e3
    # kp12 = 1.2e4
    # kp13 = 1.5e4
    # kp14 = 6.7e3
    # # 链转移因子
    # ktr11 = 3.4e2
    # ktr12 = 3.0e2
    # ktr13 = 2.5e2
    # ktr14 = 2.7e1
    # ktM11 = 1.4e1
    # ktM12 = 9.7e0
    # ktM13 = 3.5e0
    # ktM14 = 5.5e-1
    # # 催化剂失活频率因子
    # kd11 = 0.65
    # kd12 = 0.65
    # kd13 = 0.65
    # kd14 = 0.65
    num_epochs =10000
    net=net_model.PINN_Model(x_train, t_train,x_obs,t_obs,Mn_obs,Mw_obs,PR_loaded, params, device, layers,num_epochs,lb,ub)
    net.train()






if __name__ == '__main__':
     main()