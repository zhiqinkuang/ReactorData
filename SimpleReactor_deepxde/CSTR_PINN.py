import numpy as np

import deepxde as dde

# 设置 backend 为 pytorch
# 导入 PyTorch 后端
from deepxde.backend import torch

# 确保 PyTorch 后端被正确设置
# 该模型只是作为参考
import matplotlib.pyplot as plt
from scipy.io import loadmat

# 引入的 all_data 类型为 list
data = np.load('label2.npy', allow_pickle=True).item()
# 分别赋值给对应变量
time_loaded = data['time']
x_loaded = data['x']

# all_data = np.hsplit(np.loadtxt("改变单位-实验2.dat"), [1])
#  hsplit 后将时间与数据分开返回值为数组

# t = all_data[0]
# y = all_data[1]

# all_data_arr = np.hstack((t, y))   # 再拼接为数组
# data = all_data_arr[1:, :]    # 去除第一组空数据

data_t = time_loaded
data_y = x_loaded

data_C = data_y[:, 0:1]
data_S0 = data_y[:, 1:2]
data_M = data_y[:, 2:3]
data_H = data_y[:, 3:4]

data_Y0 = data_y[:, 4:5]
data_Y1 = data_y[:, 5:6]
data_Y2 = data_y[:, 6:7]

data_X0 = data_y[:, 7:8]
data_X1 = data_y[:, 8:9]
data_X2 = data_y[:, 9:10]
data_SX0 = data_y[:, 10:11]
data_SX1 = data_y[:, 11:12]
data_SX2 = data_y[:, 12:13]

#参数定义
kp_ = dde.Variable(0.7)     # 9000
# ki_ = kp_
ktb_ = dde.Variable(0.4)    # 4.5
ktH_ = dde.Variable(0.4)    # 500
kd_ = dde.Variable(0.0005)     # 0
kCSA0_ = dde.Variable(0.8)  # 0.9e5
var_list_ = [kp_,ktb_,ktH_,kd_,kCSA0_]


def ode(t, y):
    C =  y[:, 0:1]
    S0 = y[:, 1:2]
    M = y[:, 2:3]
    H2 = y[:, 3:4]

    Y0 = y[:, 4:5]
    Y1 = y[:, 5:6]
    Y2 = y[:, 6:7]

    X0 = y[:, 7:8]
    X1 = y[:, 8:9]
    X2 = y[:, 9:10]

    SX0 = y[:, 10:11]
    SX1 = y[:, 11:12]
    SX2 = y[:, 12:13]

    # 操作变量
    Min = 60 * 2 / 600
    Cin = 60 * 7.78e-7 / 600
    Sin = 60 * 7.78e-4 / 600
    Hin = 60 * 0.005 / 600
    tau = 10
    s = 60 * 1 / 600


    kp = kp_ * 1e4 * 60
    ki = kp
    ktb = ktb_ * 10 * 60
    # ktb = 5 * 60
    # ktH = 0.5e3 * 60
    ktH = ktH_ * 1e3 * 60
    # kd = 0.001 * 60
    kd = kd_ * 60
    # kCSA0 = 0.9e5 * 60
    kCSA0 = kCSA0_ * 1e5 * 60
    kCSA = kCSA0

    dt1 = t - torch.tensor([60 * 1.5])
    dt2 = t - torch.tensor([60 * 3.0])
    dt3 = t - torch.tensor([60 * 4.5])

    dCdt = dde.grad.jacobian(y, t, i=0, j=0)
    dS0dt = dde.grad.jacobian(y, t, i=1, j=0)
    dMdt = dde.grad.jacobian(y, t, i=2, j=0)
    dH2dt = dde.grad.jacobian(y, t, i=3, j=0)

    dY0dt = dde.grad.jacobian(y, t, i=4, j=0)
    dY1dt = dde.grad.jacobian(y, t, i=5, j=0)
    dY2dt = dde.grad.jacobian(y, t, i=6, j=0)

    dX0dt = dde.grad.jacobian(y, t, i=7, j=0)
    dX1dt = dde.grad.jacobian(y, t, i=8, j=0)
    dX2dt = dde.grad.jacobian(y, t, i=9, j=0)

    dSX0dt = dde.grad.jacobian(y, t, i=10, j=0)
    dSX1dt = dde.grad.jacobian(y, t, i=11, j=0)
    dSX2dt = dde.grad.jacobian(y, t, i=12, j=0)


    return [
        dCdt + (ki * M + kd + s) * C - (ktb + ktH * H2 + kCSA0 * S0) * Y0 - Cin,
        dS0dt + (kCSA0 * Y0 + s) * S0 - Sin - 0.5 *(torch.sign(dt2) + 1) * Sin,
        dMdt + (ki * C + kp * Y0 + s) * M - Min - 0.5 * (torch.sign(dt1) + 1) * Min,
        dH2dt + (ktH * Y0 + s) * H2 - Hin - 0.5 * (torch.sign(dt3) + 1) * Hin,

        dY0dt - (ki * M * C) + (ktb + ktH * H2 + kd + kCSA0 * S0 + s) * Y0,
        dY1dt - (ki * M * C) - (kp * M * Y0) + (ktb + ktH * H2 + kd + kCSA0 * S0 + kCSA * SX0 + s) * Y1 - kCSA * SX1 * Y0,
        dY2dt - (ki * M * C) - (kp * M * (Y0 + 2 * Y1)) + (ktb + ktH * H2 + kd + kCSA0 * S0 + kCSA * SX0 + s) * Y2 - kCSA * SX2 * Y0,
        # 这里x0 x1 x2 其实是 文献里面的N0 N1 N2
        dX0dt - ki * M * C + s * Y0 + s * X0 + s * SX0,
        dX1dt - ki * M * C - kp * M * Y0 + s * Y1 + s * X1 + s * SX1,
        dX2dt - ki * M * C - kp * M * Y0 - 2 * kp * M * Y1 + s * Y2 + s * X2 + s * SX2,

        dSX0dt - kCSA0 * S0 * Y0 + s * SX0,
        dSX1dt - (kCSA0 * S0 + kCSA * SX0) * Y1 + (kCSA * Y0 + s) * SX1,
        dSX2dt - (kCSA0 * S0 + kCSA * SX0) * Y2 + (kCSA * Y0 + s) * SX2,
    ]


geom = dde.geometry.TimeDomain(data_t[0, 0], data_t[-1, 0])

n = len(data_t)

idx = np.append(
    np.random.choice(np.arange(1, n - 1), size=100, replace=False), [0, n - 1]  # [0,n-1] 表示开头和末尾
)

observer_X0 = dde.PointSetBC(data_t[idx], data_X0[idx], component=7)
observer_X1 = dde.PointSetBC(data_t[idx], data_X1[idx], component=8)
observer_X2 = dde.PointSetBC(data_t[idx], data_X2[idx], component=9)

data = dde.data.PDE(geom, ode, [observer_X0, observer_X1, observer_X2], anchors=data_t)

layer_size = [1] + [256] * 5 + [13]
activation = "swish"
initializer = "Glorot normal"
net = dde.maps.FNN(layer_size, activation, initializer)


def input_transform(t):
    t = t / (100)
    return t


net.apply_feature_transform(input_transform)



def output_transform(t, y):
    idx = 358
    k = (data_y[idx] - data_y[0]) / (data_t[idx] - data_t[0])
    b = (data_t[idx] * data_y[0] - data_t[0] * data_y[idx]) / (data_t[idx] - data_t[0])
    linear = torch.as_tensor(k) * t + torch.as_tensor(b)
    factor = torch.tanh(t) * torch.tanh(idx - t)
    return linear + factor * torch.Tensor([1e-10, 1e-6, 1e-2, 1e-4, 1e-8, 1e-5, 0.01, 1e-4, 0.1, 1e2, 1e-5, 0.01, 1e2]) * y

net.apply_output_transform(output_transform)
model = dde.Model(data, net)


first_train = 10000
callbackperiod = 1000
maxepochs = 20000

model.compile("adam", lr=1e-3, loss_weights=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e8, 1e2, 1e-4])
model.train(epochs=first_train, display_every=1000)
model.compile(
    "adam",
    lr=1e-5,
    loss_weights=[1e8, 1e9, 1e2 ,1e8, 1e8, 1e2, 1e-6, 1e7, 1e2, 1e-4, 1e10, 1e2, 1e-6, 1e9, 1e3, 1e-4],
    external_trainable_variables=var_list_,
)

variablefilename = "1106-结果2.dat"
variable = dde.callbacks.VariableValue(
    var_list_, period=callbackperiod, filename=variablefilename, precision=3
)

losshistory, train_state = model.train(
    epochs=maxepochs, display_every=1000, callbacks=[variable], disregard_previous_best=True
)

dde.saveplot(losshistory, train_state, issave=True, isplot=True)

