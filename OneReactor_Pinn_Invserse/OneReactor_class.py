import numpy as np
from math import log, log10
from numpy import logspace
import ReactorOne_model as r1
from scipy.integrate import solve_ivp
import csv
import pandas as pd

class InitialReactor:
    def __init__(self):
        self.reactor=self.init_data()

    def pid_controller(bulk_u, pid_parameter, e):
        Kp, Ki, Kd = pid_parameter  # PID参数

        # 计算偏差信号
        e_n = e[0]
        e_n_1 = e[1]
        e_n_2 = e[2]

        # 更新积分器和微分器
        e_kp = e_n - e_n_1
        e_ki = e_n
        e_kd = e_n - 2 * e_n_1 + e_n_2

        # 计算控制器输出
        u = bulk_u + (Kp * e_kp + Ki * e_ki + Kd * e_kd)

        if u < 0:
            u = 0

        u_next = u

        return u_next
    def const_params(self):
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

        # 初始反应器1参数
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

        # 反应器1输出
        kp1=[kp11,kp12,kp13,kp14]
        ktr1=[ktr11,ktr12,ktr13,ktr14]
        ktM1 = [ktM11, ktM12, ktM13, ktM14]
        kd1 = [kd11, kd12, kd13, kd14]



        return kp1,ktr1,ktM1,kd1
    def init_data(self):
        # 初始化
        bulk1_C3H6 = np.loadtxt('bulk1_C3H6_3600_EX.txt', delimiter=",")
        bulk2_C3H6 = np.loadtxt('bulk2_C3H6_3600_EX.txt', delimiter=",")
        bulk3_C3H6 = np.loadtxt('bulk3_C3H6_3600_EX.txt', delimiter=",")

        # 切换氢气(修改数据)
        bulk2_H2 = np.loadtxt('bulk2_H2_3600_EX.txt', delimiter=",")
        bulk3_H2 = np.loadtxt('bulk3_H2_3600_EX.txt', delimiter=",")
        # 初始控制量
        bulk1_u = np.loadtxt('bulk1_u_ex.txt', delimiter=",")
        bulk2_u = np.loadtxt('bulk2_u_ex.txt', delimiter=",")
        bulk3_u = np.loadtxt('bulk3_u_ex.txt', delimiter=",")
        # 读取误差数据,读取初始误差
        bulk1_error = np.loadtxt('bulk1_error.txt', delimiter=",")
        bulk2_error = np.loadtxt('bulk2_error.txt', delimiter=",")
        bulk3_error = np.loadtxt('bulk3_error.txt', delimiter=",")
        # 初始状态
        filename = 'initial_state.xls'
        df = pd.read_excel(filename, header=None, nrows=1)
        initial_state = df.values
        initial_state = initial_state.flatten()
        init_state1= initial_state[0:35]
        init_state2 = initial_state[35:70]
        init_state3 = initial_state[70:105]
        siz = bulk1_C3H6.shape
        # 数据点的数量
        time_point = siz[0]

        # 系统固定参数

        Mp = 42  #单体分子量
        MH2 = 2 # 氢气分子量
        MC = 189.7 # 催化剂分子量
        MCO = 114.2  #助催化剂分子量

        E = 50
        Ed = 4.1844

        Ti = 0.0002  # 位点浓度
        Tcwin_1 = 8 #冷却水入口温度
        Tin_1 = 18 #液相丙烯入口温度
        Tin_2 = 70  # bulk2进料温度
        Tcwin_2 = 45  # bulk2冷却水进料温度
        Tin_3 = 70  # bulk2进料温度
        Tcwin_3 = 45  # bulk2冷却水进料温度
        Df1 = 1.01
        Df2 = 1.18
        Df3 = 1.1
        Vr1 = 1
        Vr2 = 49
        Vr3 = 49
        # vcr_1和vcr_2
        Vcr_1= 0.2
        Vcr_2= 10
        Vcr_3 = 10
        # 面积
        A_1=127
        A_2=173
        A_3=173

        # 密度
        rhou_p = 910 #聚丙烯密度
        rhou_c = 1900 #主催化剂密度
        rhoucw = 997 #冷却水密度
        # 聚丙烯比热容
        Cpp=2.25
        # 冷却水比热容
        Cpcw=4.2
        a=2.785
        b=-9.18e-3
        c=2.93e-5

        # 获得固定的参数
        kp1,ktr1,ktM1,kd1=self.const_params()

        # 温度设定
        # 温度设定值
        T_aim1 = 18
        T_aim2 = 70
        T_aim3 = 70
        rhouM1 = 263.7
        rhouM2 = 6.746
        rhouM3 = 0.0143

        K = 19.7667
        K1 = K * 3600

        R = 8.314
        deltaHR = -8.583e4 #丙烯聚合反应热
        KaA = 0.032
        KaM = 50

        Kp1, Ki1, Kd1 = 0, 0, 0
        # Kp1, Ki1, Kd1 = 0, 0, 0
        pid_parameter1 = [Kp1, Ki1, Kd1]


        # 时间的设置
        t0 = 0
        ts = 1 / 60
        stable_point = time_point
        time = np.linspace(t0, t0 + (stable_point - 1) * ts, stable_point)



        # 建立各个反应器罐的模型
        reactor1 = r1.Reactor1(Df1, Mp, MH2, Vcr_1, A_1, rhou_p, rhou_c, rhoucw, E, Ed, rhouM1, rhouM2, rhouM3, K1, R, deltaHR,Ti, Tcwin_1, Tin_1, Cpp, Cpcw, a, b, c, Vr1, MC, MCO, KaA, KaM, bulk1_u, init_state1, kp1, ktr1, kd1,ktM1)
        self.reactor = reactor1
        self.init_state1=init_state1


