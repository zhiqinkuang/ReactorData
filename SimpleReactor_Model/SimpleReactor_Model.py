# Model revision 2026-11-18: slots 7:10 are total moments N0,N1,N2.
# Legacy X0/X1/X2 names in this module refer to total moments, not dead chains.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from pathlib import Path
# 加载数据并分割成时间和相应的数据
all_data = np.hsplit(np.loadtxt(Path(__file__).with_name("改变单位-实验2.dat")), [1])

t = all_data[0]  # 时间数据
y = all_data[1]  # 其他数据

# 拼接为数组并去除第一行空数据
all_data_arr = np.hstack((t, y))
data = all_data_arr[1:, :]

# 提取各变量数据
data_t = data[:, 0:1]
data_y = data[:, 1:]

data_C = data_y[:, 0]
data_S0 = data_y[:, 1]
data_M = data_y[:, 2]
data_H = data_y[:, 3]

data_Y0 = data_y[:, 4]
data_Y1 = data_y[:, 5]
data_Y2 = data_y[:, 6]

data_X0 = data_y[:, 7]
data_X1 = data_y[:, 8]
data_X2 = data_y[:, 9]
data_SX0 = data_y[:, 10]
data_SX1 = data_y[:, 11]
data_SX2 = data_y[:, 12]

# 存放初始值
data_C_init = data_y[0, 0]
data_S0_init = data_y[0, 1]
data_M_init = data_y[0, 2]
data_H_init = data_y[0, 3]

data_Y0_init = data_y[0, 4]
data_Y1_init = data_y[0, 5]
data_Y2_init = data_y[0, 6]

data_X0_init = data_y[0, 7]
data_X1_init = data_y[0, 8]
data_X2_init = data_y[0, 9]

data_SX0_init = data_y[0, 10]
data_SX1_init = data_y[0, 11]
data_SX2_init = data_y[0, 12]

# 初始值列表
init_state = [
    data_C_init, data_S0_init, data_M_init, data_H_init,
    data_Y0_init, data_Y1_init, data_Y2_init,
    data_X0_init, data_X1_init, data_X2_init,
    data_SX0_init, data_SX1_init, data_SX2_init
]

def params():
    # 存放参数
    # 参数组合1
    # kp_ = 0.9
    # ktb_ = 0.45
    # ktH_ = 0.5
    # kd_ = 0.001
    # kCSA0_ = 0.85
    # 参数组合2
    # kp_ = 0.85
    # ktb_ = 0.5
    # ktH_ = 0.5
    # kd_ = 0.001
    # kCSA0_ = 0.9
    # 参数组合3
    # kp_ = 0.83
    # ktb_ = 0.5
    # ktH_ = 0.5
    # kd_ = 0.001
    # kCSA0_ = 0.92
    # 参数组合4
    # kp_ = 0.92
    # ktb_ = 0.45
    # ktH_ = 0.5
    # kd_ = 0.001
    # kCSA0_ = 0.82
    # 参数组合5
    # kp_ = 0.93
    # ktb_ = 0.45
    # ktH_ = 0.5
    # kd_ = 0.001
    # kCSA0_ = 0.8
    # 参数组合6
    kp_ = 0.94
    ktb_ = 0.43
    ktH_ = 0.4
    kd_ = 0.0012
    kCSA0_ = 0.81
    params_const = np.array([kp_, ktb_, ktH_, kd_, kCSA0_])
    return params_const

# ODE方程
def step(t, state, params_const):
    stateOut = np.zeros(13)
    [kp_, ktb_, ktH_, kd_, kCSA0_] = params_const

    # 赋值state中的各变量
    C = state[0]
    S0 = state[1]
    M = state[2]
    H2 = state[3]
    Y0 = state[4]
    Y1 = state[5]
    Y2 = state[6]
    X0 = state[7]
    X1 = state[8]
    X2 = state[9]
    SX0 = state[10]
    SX1 = state[11]
    SX2 = state[12]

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
    ktH = ktH_ * 1e3 * 60
    kd = kd_ * 60
    kCSA0 = kCSA0_ * 1e5 * 60
    kCSA = kCSA0

    # 计算时间差
    dt1 = t - 60 * 1.5
    dt2 = t - 60 * 3.0
    dt3 = t - 60 * 4.5

    # 计算每个stateOut元素
    stateOut[0] = -((ki * M + kd + s) * C - (ktb + ktH * H2 + kCSA0 * S0) * Y0 - Cin)
    stateOut[1] = -((kCSA0 * Y0 + s) * S0 - Sin - 0.5 * (np.sign(dt2) + 1) * Sin)
    stateOut[2] = -((ki * C + kp * Y0 + s) * M - Min - 0.5 * (np.sign(dt1) + 1) * Min)
    stateOut[3] = -((ktH * Y0 + s) * H2 - Hin - 0.5 * (np.sign(dt3) + 1) * Hin)

    stateOut[4] = -(-(ki * M * C) + (ktb + ktH * H2 + kd + kCSA0 * S0 + s) * Y0)
    stateOut[5] = -(-(ki * M * C) - (kp * M * Y0) + (ktb + ktH * H2 + kd + kCSA0 * S0 + kCSA * SX0 + s) * Y1 - kCSA * SX1 * Y0)
    stateOut[6] = -(-(ki * M * C) - (kp * M * (Y0 + 2 * Y1)) + (ktb + ktH * H2 + kd + kCSA0 * S0 + kCSA * SX0 + s) * Y2 - kCSA * SX2 * Y0)

    stateOut[7] = -(-ki * M * C + s * X0)
    stateOut[8] = -(-ki * M * C - kp * M * Y0 + s * X1)
    stateOut[9] = -(-ki * M * C - kp * M * Y0 - 2 * kp * M * Y1 + s * X2)

    stateOut[10] = -(-kCSA0 * S0 * Y0 + s * SX0)
    stateOut[11] = -(-(kCSA0 * S0 + kCSA * SX0) * Y1 + (kCSA * Y0 + s) * SX1)
    stateOut[12] = -(-(kCSA0 * S0 + kCSA * SX0) * Y2 + (kCSA * Y0 + s) * SX2)

    return stateOut

def main(init_state, stable_point=359, params_const=None, verbose=True):
    if params_const is None:
        params_const = params()
    init_state = np.array(init_state).flatten()
    t0 = 0
    ts = 1

    pp_all_data = np.zeros((stable_point, 13))
    for i in range(stable_point):
        if verbose:
            print(f"Iteration {i}: Initial state = {init_state}")
        pp_all_data[i, :] = init_state
        sol2 = solve_ivp(lambda t, state: step(t, state, params_const), [t0, t0 + ts], init_state, method='BDF'  )
        t = sol2.t.T
        state = sol2.y.T
        init_state = state[-1]
        t0 = t[-1]

        # init_state = sol2.y[:, -1]  # 更新初始状态
    return pp_all_data

def generate_dataset(output_path, params_const, stable_point=359):
    """使用指定动力学参数生成可复现实验数据集。"""
    state = main(init_state, stable_point, np.asarray(params_const, dtype=float), verbose=False)
    time = np.arange(stable_point, dtype=float).reshape(-1, 1)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        time=time,
        state=state,
        params=np.asarray(params_const, dtype=float)
    )

# 极速
def result(state):
    N0 = state[:,7]
    N1 = state[:,8]
    N2 = state[:,9]

    # Mn 数均
    Mn=N1/N0
    # Mw 重均
    Mw=N2/N1
    # PDI 分子分布
    PDI=Mw/Mn

    Mn = np.expand_dims(Mn, axis=1)
    Mw = np.expand_dims(Mw, axis=1)
    PDI = np.expand_dims(PDI, axis=1)

    return Mn, Mw, PDI

def plot_out(t,Mn,Mw,PDI):

    # 创建一个包含 3 行 1 列子图的画布
    # 第一个图
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, Mn, label='Mn')
    ax.set_title('Mn')
    ax.set_xlabel('Time')
    ax.set_ylabel('Mn')
    ax.legend()
    ax.grid(True)
    fig.savefig('./result_plot/Mn_plot.png')  # 保存第一个图
    plt.close(fig)  # 关闭图像

    # 第二个图
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, Mw, label='Mw')
    ax.set_title('Mw')
    ax.set_xlabel('Time')
    ax.set_ylabel('Mw')
    ax.legend()
    ax.grid(True)
    fig.savefig('./result_plot/Mw_plot.png')  # 保存第二个图
    plt.close(fig)  # 关闭图像

    # 第三个图
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, PDI, label='PDI')
    ax.set_title('PDI')
    ax.set_xlabel('Time')
    ax.set_ylabel('PDI')
    ax.legend()
    ax.grid(True)
    fig.savefig('./result_plot/PDI_plot.png')  # 保存第三个图
    plt.close(fig)  # 关闭图像



if __name__ == '__main__':
    res = main(init_state)
    Mn, Mw, PDI=result(res)
    # 将res 和 data_t 数据保持到dat文件里面
    np.save('label6.npy', {'time': data_t, 'x': res})
    # 加载并检查数据
    data = np.load('label6.npy', allow_pickle=True).item()
    # 分别赋值给对应变量
    time_loaded = data['time']
    x_loaded = data['x']
    plot_out(data_t, Mn, Mw, PDI)
    print(result)
    print("res:", res)
    print("x:", x_loaded)
