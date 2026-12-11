# 这个模型用来加载已经训练好的模型进行估计

import deepxde as dde
import numpy as np
from deepxde.backend import torch
import pickle

def gen_traindata():
    data = np.load("./Lorenz.npz")
    return data["t"], data["y"]

with open('external_variables.pkl', 'rb') as f:
    external_trainable_variables = pickle.load(f)
c1, c2, c3 = [var.item() for var in external_trainable_variables]
C1 = dde.Variable(c1)
C2 = dde.Variable(c2)
C3 = dde.Variable(c3)

# Most backends
def Lorenz_system(x, y):
    """Lorenz system.
    dy1/dx = 10 * (y2 - y1)
    dy2/dx = y1 * (15 - y3) - y2
    dy3/dx = y1 * y2 - 8/3 * y3
    """
    y1, y2, y3 = y[:, 0:1], y[:, 1:2], y[:, 2:]
    dy1_x = dde.grad.jacobian(y, x, i=0)
    dy2_x = dde.grad.jacobian(y, x, i=1)
    dy3_x = dde.grad.jacobian(y, x, i=2)
    return [
        dy1_x - C1 * (y2 - y1),
        dy2_x - y1 * (C2 - y3) + y2,
        dy3_x - y1 * y2 + C3 * y3,
    ]


# Backend JAX
# def Lorenz_system(x, y, unknowns=[C1, C2, C3]):
#     C1, C2, C3 = unknowns
#     y_val, y_fn = y
#     y1, y2, y3 = y_val[:, 0:1], y_val[:, 1:2], y_val[:, 2:3]
#     dy1_x, _ = dde.grad.jacobian(y, x, i=0)
#     dy2_x, _ = dde.grad.jacobian(y, x, i=1)
#     dy3_x, _ = dde.grad.jacobian(y, x, i=2)
#     return [
#         dy1_x - C1 * (y2 - y1),
#         dy2_x - y1 * (C2 - y3) + y2,
#         dy3_x - y1 * y2 + C3 * y3,
#     ]


def boundary(_, on_initial):
    return on_initial


geom = dde.geometry.TimeDomain(0, 3)

# Initial conditions
ic1 = dde.IC(geom, lambda X: -8, boundary, component=0)
ic2 = dde.IC(geom, lambda X: 7, boundary, component=1)
ic3 = dde.IC(geom, lambda X: 27, boundary, component=2)

# Get the train data
observe_t, ob_y = gen_traindata()
# observe_t = observe_t.reshape(-1, 1)
observe_y0 = dde.PointSetBC(observe_t, ob_y[:, 0:1], component=0)
observe_y1 = dde.PointSetBC(observe_t, ob_y[:, 1:2], component=1)
observe_y2 = dde.PointSetBC(observe_t, ob_y[:, 2:3], component=2)


data = dde.data.PDE(
    geom,
    Lorenz_system,
    [ic1, ic2, ic3, observe_y0, observe_y1, observe_y2],
    num_domain=400,
    num_boundary=2,
    anchors=observe_t,
)

net = dde.nn.FNN([1] + [40] * 4 + [3], "tanh", "Glorot uniform")
model = dde.Model(data, net)
# model.net.load_state_dict(torch.load("model/models.pth"))

model.load_state_dict(torch.load('model/checkpoint.pth'))

variable = dde.callbacks.VariableValue(
    external_trainable_variables, period=1000, filename="variables3.dat"
)

# train adam
model.compile(
    "adam",
    lr=1e-5,  # 较小的学习率，用于微调
   external_trainable_variables=external_trainable_variables
)
losshistory, train_state = model.train(epochs=10000, callbacks=[variable])

# train lbfgs (not implemented in JAX)
# model.compile("L-BFGS", external_trainable_variables=external_trainable_variables)
losshistory, train_state = model.train(epochs=10000,callbacks=[variable])
# 输出训练完成后的参数值
print("test:",C1,C2,C3)
dde.saveplot(losshistory, train_state, issave=True, isplot=True)

