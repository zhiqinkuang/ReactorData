import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

C1true = 8
C2true = 12
C3true = 8 / 3

# time points
maxtime = 3
time = np.linspace(0, maxtime, 200)


# interpolate time / lift vectors (for using exogenous variable without fixed time stamps)



# Modified Lorenz system (with exogenous input)
def LorezODE(x, t):
    x1, x2, x3 = x
    dxdt = [
        C1true * (x2 - x1),
        x1 * (C2true - x3) - x2,
        x1 * x2 - C3true * x3,
    ]
    return dxdt


# initial condition
x0 = [-8, 7, 27]

# solve ODE
x = odeint(LorezODE, x0, time)
# 保存时间和结果到 labels.npz 文件
np.savez('state2.npz', t=time, x=x,c1=C1true,c2=C2true,c3=C3true)

# 加载并检查数据
data = np.load('state.npz', allow_pickle=True)
# 分别赋值给对应变量
time_loaded = data['t']
x_loaded = data['x']

# 确认加载的数据是否正确
print('Loaded time:', time_loaded)
print('Loaded x:', x_loaded)
# plot results
plt.plot(time, x)
plt.xlabel("time")
plt.ylabel("x(t)")
plt.show()