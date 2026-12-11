import torch
import SimpleReactor_Model_retrain as net_model
import numpy as np

def main():
    # ***************加载训练数据**************
    all_data = np.hsplit(np.loadtxt("改变单位-实验2.dat"), [1])
    t = all_data[0]
    y = all_data[1]
    np.random.seed(886)

    all_data_arr = np.hstack((t, y))  # 再拼接为数组
    data = all_data_arr[1:, :]  # 去除第一组空数据

    t_train = data[:, 0:1]/100.0
    x_train = data[:, 1:]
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
    layers =[1,100,100,100,100,100,13]
    params_init=np.array([0.7,0.4,0.4,0.0005,0.8])
    x_i = x_train[0,:]
    t_i = t_train[0,:]
    num_epochs = 100000
    weights =[1e8, 1e9, 1e2 ,1e8, 1e8, 1e2, 1e-6, 1e7, 1e2, 1e-4, 1e10, 1e2, 1e-6, 1e9, 1e3, 1e-4]
    lr=1e-5
    path ='first_step.pth'
    net=net_model.PINN_Model(x_train, t_train,x_obs,t_obs,x_i,t_i,device,num_epochs,weights,lr,path)
    net.train()

    # ***************训练模型**************



if __name__ == '__main__':
     main()