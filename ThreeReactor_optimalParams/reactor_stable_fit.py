import numpy as np
from math import log, log10
from numpy import logspace
import reactor_one as r1
import reactor_two as r2
import reactor_three as r3
from scipy.integrate import solve_ivp
import csv
import pandas as pd
import pickle
import math

class AllReactor():
    def __int__(self):
        self.const_params()
    def pid_controller(self,bulk_u, pid_parameter, e):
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

    def opt_params(self,x):
        [kp21,kp22,kp23,kp24,ktr21,ktr22,ktr23,ktr24,ktM21,ktM22,ktM23,ktM24,kd2]=x
        # 反应器1参数
        self.kp11 = 5.2e3
        self.kp12 = 1.2e4
        self.kp13 = 1.5e4
        self.kp14 = 6.7e3
        # 链转移因子
        self.ktr11 = 3.4e2
        self.ktr12 = 3.0e2
        self.ktr13 = 2.5e2
        self.ktr14 = 2.7e1
        self.ktM11 = 1.4e1
        self.ktM12 = 9.7e0
        self.ktM13 = 3.5e0
        self.ktM14 = 5.5e-1
        # 催化剂失活频率因子
        self.kd11 = 0.65
        self.kd12 = 0.65
        self.kd13 = 0.65
        self.kd14 = 0.65

        # 反应器2参数
        self.kp21 = kp21
        self.kp22 = kp22
        self.kp23 = kp23
        self.kp24 = kp24

        self.ktr21 = ktr21
        self.ktr22 = ktr22
        self.ktr23 = ktr23
        self.ktr24 = ktr24
        self.ktM21 = ktM21
        self.ktM22 = ktM22
        self.ktM23 = ktM23
        self.ktM24 = ktM24
        # 催化剂失活频率因子
        self.kd2 = kd2
        self.kd21 = self.kd2
        self.kd22 = self.kd2
        self.kd23 = self.kd2
        self.kd24 = self.kd2

        # 反应器3参数
        self.kp31 = self.kp21
        self.kp32 = self.kp22
        self.kp33 = self.kp23
        self.kp34 = self.kp24
        self.ktr31 = self.ktr21
        self.ktr32 = self.ktr22
        self.ktr33 = self.ktr23
        self.ktr34 = self.ktr24
        self.ktM31 = self.ktM21
        self.ktM32 = self.ktM22
        self.ktM33 = self.ktM23
        self.ktM34 = self.ktM24

        self.kd3 = self.kd2
        self.kd31 = self.kd3
        self.kd32 = self.kd3
        self.kd33 = self.kd3
        self.kd34 = self.kd3

        # 反应器1输出
        kp1 = [self.kp11, self.kp12, self.kp13, self.kp14]
        ktr1 = [self.ktr11, self.ktr12, self.ktr13, self.ktr14]
        ktM1 = [self.ktM11, self.ktM12, self.ktM13, self.ktM14]
        kd1 = [self.kd11, self.kd12, self.kd13, self.kd14]

        # 反应器2输出
        kp2 = [self.kp21, self.kp22, self.kp23, self.kp24]
        ktr2 = [self.ktr21, self.ktr22, self.ktr23, self.ktr24]
        ktM2 = [self.ktM21, self.ktM22, self.ktM23, self.ktM24]
        kd2 = [self.kd21, self.kd22, self.kd23, self.kd24]

        # 反应器3输出
        kp3 = [self.kp31, self.kp32, self.kp33, self.kp34]
        ktr3 = [self.ktr31, self.ktr32, self.ktr33, self.ktr34]
        ktM3 = [self.ktM31, self.ktM32, self.ktM33, self.ktM34]
        kd3 = [self.kd31, self.kd32, self.kd33, self.kd34]

        return kp1, kp2, kp3, ktr1, ktr2, ktr3, ktM1, ktM2, ktM3, kd1, kd2, kd3


    def const_params(self):
        # 反应器1参数
        self.kp11 = 5.2e3
        self.kp12 = 1.2e4
        self.kp13 = 1.5e4
        self.kp14 = 6.7e3
        # 链转移因子
        self.ktr11 = 3.4e2
        self.ktr12 = 3.0e2
        self.ktr13 = 2.5e2
        self.ktr14 = 2.7e1
        self.ktM11 = 1.4e1
        self.ktM12 = 9.7e0
        self.ktM13 = 3.5e0
        self.ktM14 = 5.5e-1
        # 催化剂失活频率因子
        self.kd11 = 0.65
        self.kd12 = 0.65
        self.kd13 = 0.65
        self.kd14 = 0.65

        # 反应器2参数
        self.kp21 = 3.2e5
        self.kp22 = 7.0e5
        self.kp23 = 8.5e5
        self.kp24 = 3.5e5

        self.ktr21 = 1.2E+04
        self.ktr22 = 7.5E+03
        self.ktr23 = 3.6E+03
        self.ktr24 = 8.5E+02
        self.ktM21 = 1.0e3
        self.ktM22 = 7.5e2
        self.ktM23 = 3e2
        self.ktM24 = 3e1
        # 催化剂失活频率因子
        self.kd2 = 0.65
        self.kd21 = self.kd2
        self.kd22 = self.kd2
        self.kd23 = self.kd2
        self.kd24 = self.kd2

        # 反应器3参数
        self.kp31 = self.kp21
        self.kp32 = self.kp22
        self.kp33 = self.kp23
        self.kp34 = self.kp24
        self.ktr31 = self.ktr21
        self.ktr32 = self.ktr22
        self.ktr33 = self.ktr23
        self.ktr34 = self.ktr24
        self.ktM31 = self.ktM21
        self.ktM32 = self.ktM22
        self.ktM33 = self.ktM23
        self.ktM34 = self.ktM24

        self.kd3 =  self.kd2
        self.kd31 = self.kd3
        self.kd32 = self.kd3
        self.kd33 = self.kd3
        self.kd34 = self.kd3


    # 反应器1输出
        kp1=[self.kp11,self.kp12,self.kp13,self.kp14]
        ktr1=[self.ktr11,self.ktr12,self.ktr13,self.ktr14]
        ktM1 = [self.ktM11, self.ktM12, self.ktM13, self.ktM14]
        kd1 = [self.kd11, self.kd12, self.kd13, self.kd14]

# 反应器2输出
        kp2=[self.kp21,self.kp22,self.kp23,self.kp24]
        ktr2=[self.ktr21,self.ktr22,self.ktr23,self.ktr24]
        ktM2= [self.ktM21, self.ktM22, self.ktM23, self.ktM24]
        kd2= [self.kd21, self.kd22, self.kd23, self.kd24]

# 反应器3输出
        kp3=[self.kp31,self.kp32,self.kp33,self.kp34]
        ktr3=[self.ktr31,self.ktr32,self.ktr33,self.ktr34]
        ktM3= [self.ktM31, self.ktM32, self.ktM33, self.ktM34]
        kd3= [self.kd31, self.kd32, self.kd33, self.kd34]

        return kp1,kp2,kp3,ktr1,ktr2,ktr3,ktM1,ktM2,ktM3,kd1,kd2,kd3
    def model_out(self,x):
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
        # kp1, kp2, kp3, ktr1, ktr2, ktr3, ktM1, ktM2, ktM3, kd1, kd2, kd3=self.const_params()
        # 根据优化参数

        kp1, kp2, kp3, ktr1, ktr2, ktr3, ktM1, ktM2, ktM3, kd1, kd2, kd3 = self.opt_params(x)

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
        K2 = K * 3600
        K3 = K * 3600
        R = 8.314
        deltaHR = -8.583e4 #丙烯聚合反应热
        KaA = 0.032
        KaM = 50

        Kp1, Ki1, Kd1 = 0, 0, 0
        # Kp1, Ki1, Kd1 = 0, 0, 0
        pid_parameter1 = [Kp1, Ki1, Kd1]

        Kp2, Ki2, Kd2 = 0, 0, 0
        # Kp1, Ki1, Kd1 = 0, 0, 0
        pid_parameter2 = [Kp2, Ki2, Kd2]

        Kp3, Ki3, Kd3 = 0, 0, 0
        # Kp1, Ki1, Kd1 = 0, 0, 0
        pid_parameter3 = [Kp3, Ki3, Kd3]
        # 时间的设置
        t0 = 0
        ts = 1 / 60
        stable_point = time_point
        time = np.linspace(t0, t0 + (stable_point - 1) * ts, stable_point)

        # 统计反应器的输出结果
        bulk1_result = np.zeros((stable_point, 11))
        bulk2_result = np.zeros((stable_point, 11))
        bulk3_result = np.zeros((stable_point, 11))

        # 建立各个反应器罐的模型
        reactor1 = r1.Reactor1(Df1, Mp, MH2, Vcr_1, A_1, rhou_p, rhou_c, rhoucw, E, Ed, rhouM1, rhouM2, rhouM3, K1, R, deltaHR,Ti, Tcwin_1, Tin_1, Cpp, Cpcw, a, b, c, Vr1, MC, MCO, KaA, KaM, bulk1_u, init_state1, kp1, ktr1, kd1,ktM1)
        F1out,res1 = reactor1.Flowout(init_state1,bulk1_u)
        reactor2 = r2.Reactor2(Df2, Mp, MH2, Vcr_2, A_2, rhou_p, rhou_c, rhoucw, E, Ed, rhouM1, rhouM2, rhouM3, K2, R, deltaHR,Ti, Tcwin_2, Tin_2, Cpp, Cpcw, a, b, c, Vr2, MC, MCO, KaA, KaM, bulk2_u, init_state2, kp2, ktr2, kd2, ktM2, F1out)
        F2out, res2 = reactor2.Flowout(init_state2,bulk2_u,F1out)
        reactor3 = r3.Reactor3(Df3, Mp, MH2, Vcr_3, A_3, rhou_p, rhou_c, rhoucw, E, Ed, rhouM1, rhouM2, rhouM3, K3, R, deltaHR,Ti, Tcwin_3, Tin_3, Cpp, Cpcw, a, b, c, Vr3, MC, MCO, KaA, KaM, bulk3_u, init_state3, kp3, ktr3, kd3, ktM3, F2out)
        F3out, res3 = reactor3.Flowout(init_state3, bulk3_u, F2out)
        pp_all_data = np.zeros((stable_point, 105))
        state_result = np.zeros((stable_point, 105))

        bulk1_result[0, :] = res1
        bulk2_result[0, :] = res2
        bulk3_result[0, :] = res3




        # 进行迭代
        for i in range(stable_point):
            # 保存每次迭代的次数
            pp_all_data[i, :] = initial_state
            init_state1 = initial_state[0:35]
            init_state2 = initial_state[35:70]
            init_state3 = initial_state[70:105]

            # 获得反应器问题
            Tr_1 = initial_state[33]
            Tr_2 = initial_state[68]
            Tr_3 = initial_state[103]

            # **** 反应器1的迭代 *****
            # PID控制
            bulk1_error[0] = T_aim1 - Tr_1
            pidout = self.pid_controller(bulk1_u[4], pid_parameter1, bulk1_error)
            bulk1_u[4] = pidout
            # 更新误差
            bulk1_error[2] = bulk1_error[1]
            bulk1_error[1] = bulk1_error[0]
            # 反应器进行调度
            sol = solve_ivp(lambda t, state: reactor1.step(state, bulk1_u), [t0, t0 + ts], init_state1, method='BDF')
            t = sol.t.T
            state = sol.y.T
            init_state1 = state[-1]
            initial_state[0:35] = init_state1

            # **** 反应器2的迭代 *****
            bulk2_error[0] = T_aim2 - Tr_2
            pidout = self.pid_controller(bulk2_u[2], pid_parameter2, bulk2_error)
            bulk2_u[2] = pidout
            # 更新误差
            bulk2_error[2] = bulk2_error[1]
            bulk2_error[1] = bulk2_error[0]

            # 迭代计算
            sol2 = solve_ivp(lambda t, state2: reactor2.step(state2, bulk2_u, F1out), [t0, t0 + ts], init_state2,method='BDF')
            state2 = sol2.y.T
            # 更新初始状态
            init_state2 = state2[-1]
            initial_state[35:70] = init_state2
            # 更新第一反应器的输出
            F1out, res1 = reactor1.Flowout(init_state1, bulk1_u)
            bulk1_result[i, :] = res1


            # **** 反应器3的迭代 *****
            bulk3_error[0] = T_aim3 - Tr_3
            pidout3 = self.pid_controller(bulk3_u[2], pid_parameter3, bulk3_error)
            bulk3_u[2] = pidout3
            # 更新误差
            bulk3_error[2] = bulk3_error[1]
            bulk3_error[1] = bulk3_error[0]

            # 反应器进行调度
            sol3 = solve_ivp(lambda t, state3: reactor3.step(state3, bulk3_u, F2out), [t0, t0 + ts], init_state3, method='BDF')
            state3 = sol3.y.T
            init_state3 = state3[-1]
            initial_state[70:105] = init_state3
            # 更新
            F2out, res2 = reactor2.Flowout(init_state2, bulk2_u, F1out)
            bulk2_result[i, :] = res2

            F3out, res3 = reactor3.Flowout(init_state3, bulk3_u, F2out)
            bulk3_result[i, :] = res3


            # result[i, :] = model.result(initial_state)
            t0 = t[-1]
            state_result[i, :] = initial_state


        # 打印关键结果
        # print("init r2",initial_state[35:70])
        # print("last 10 r2",state_result[-10:-1,35:70])
        # print("lastest data",initial_state)
        # print("F1out",F1out)
        # print(time)
        [Mn2, Mw2, PR2, W2, W2_1, W2_2, W2_3, W2_4] = reactor2.get_plot_result(bulk2_result)
        [Mn3, Mw3, PR3, W3, W3_1, W3_2, W3_3, W3_4] = reactor3.get_plot_result(bulk3_result)

        # # 创建变量字典
        # variables = {
        #     'Mn2': Mn2, 'Mw2': Mw2, 'PR2': PR2, 'W2': W2, 'W2_1': W2_1,
        #     'W2_2': W2_2, 'W2_3': W2_3, 'W2_4': W2_4, 'Mn3': Mn3, 'Mw3': Mw3,
        #     'PR3': PR3, 'W3': W3, 'W3_1': W3_1, 'W3_2': W3_2, 'W3_3': W3_3, 'W3_4': W3_4
        # }
        #
        # # 保存字典到文件
        # with open('mock_data.pkl', 'wb') as file:
        #     pickle.dump(variables, file)

        return [Mn2, Mw2, PR2, W2, W2_1, W2_2, W2_3, W2_4, Mn3, Mw3, PR3, W3, W3_1, W3_2, W3_3, W3_4]

    def stable_fitness(self,x):
        # [Mn2, Mw2, PR2, W2, W2_1, W2_2, W2_3, W2_4, Mn3, Mw3, PR3, W3, W3_1, W3_2, W3_3, W3_4]=self.model_out()
        with open('mock_data.pkl', 'rb') as file:
            loaded_variables = pickle.load(file)
        # 这里使用的模拟的模型输出数据
        # 将字典中的值赋给变量
        Mn2_data = loaded_variables['Mn2']
        Mw2_data = loaded_variables['Mw2']
        PR2_data = loaded_variables['PR2']
        W2_data = loaded_variables['W2']
        W2_1_data = loaded_variables['W2_1']
        W2_2_data = loaded_variables['W2_2']
        W2_3_data = loaded_variables['W2_3']
        W2_4_data = loaded_variables['W2_4']
        Mn3_data = loaded_variables['Mn3']
        Mw3_data = loaded_variables['Mw3']
        PR3_data = loaded_variables['PR3']
        W3_data = loaded_variables['W3']
        W3_1_data = loaded_variables['W3_1']
        W3_2_data = loaded_variables['W3_2']
        W3_3_data = loaded_variables['W3_3']
        W3_4_data = loaded_variables['W3_4']


        [Mn2, Mw2, PR2, W2, W2_1, W2_2, W2_3, W2_4, Mn3, Mw3, PR3, W3, W3_1, W3_2, W3_3, W3_4]=self.model_out(x)

        # 计算误差
        fit1=(PR2_data[-1] - PR2[-1])**2
        fit2=(PR3_data[-1] - PR3[-1])**2

        fit3=(Mn2_data[-1] - Mn2[-1])**2
        fit4=(Mw2_data[-1] - Mw2[-1])**2

        fit5=(Mn3_data[-1] - Mn3[-1])**2
        fit6=(Mw3_data[-1] - Mw3[-1])**2

        fit7 = sum((ai - bi) ** 2 for ai, bi in zip(W2, W2_data))+sum((ai - bi) ** 2 for ai, bi in zip(W3, W3_data))
        fit8 = sum((ai - bi) ** 2 for ai, bi in zip(W2_1, W2_1_data))+sum((ai - bi) ** 2 for ai, bi in zip(W3_1, W3_1_data))
        fit9 = sum((ai - bi) ** 2 for ai, bi in zip(W2_2, W2_2_data))+sum((ai - bi) ** 2 for ai, bi in zip(W3_2, W3_2_data))
        fit10 = sum((ai - bi) ** 2 for ai, bi in zip(W2_3, W2_3_data))+sum((ai - bi) ** 2 for ai, bi in zip(W3_3, W3_3_data))
        fit11 = sum((ai - bi) ** 2 for ai, bi in zip(W2_4, W2_4_data))+sum((ai - bi) ** 2 for ai, bi in zip(W3_4, W3_4_data))

        # 调整fitness

        # 将loss变量存入列表中，便于循环处理
        losses = [fit1, fit2, fit3, fit4, fit5, fit6, fit7, fit8, fit9, fit10, fit11]

        # 遍历每个loss变量，检查是否为非实数或NaN
        for i in range(len(losses)):
            if not math.isfinite(losses[i]):  # 检查是否为实数且不是NaN
                losses[i] = 1e20

        # 将处理后的loss变量赋值回原变量
        fit1, fit2, fit3, fit4, fit5, fit6, fit7, fit8, fit9, fit10,fit11 = losses
        fit_all = 0.95*(fit1+fit2)+0.05*(fit3+fit4+fit5+fit6+fit7+fit8+fit9+fit10+fit11)
        print("fit1:", fit1, "fit2:", fit2, "fit3:", fit3, "fit4:", fit4, "fit5:", fit5, "fit6:", fit6, "fit7:", fit7,
              "fit8:", fit8,"fit9:", fit9, "fit10:", fit10, "fit11:", fit11)
        print("fitness:",fit_all)
        return fit_all














    # for i in range(stable_point):
    #     # 保存每次迭代的次数
    #     pp_all_data[i, :] = initial_state
    #     init_state1 = initial_state[0:35]
    #     init_state2 = initial_state[35:70]
    #
    #     # 获得每个反应器问题
    #     Tr_2 = initial_state[68]
    #
    #     # PID控制
    #     # bulk1_error[0] = T_aim1 - Tr_1
    #     # pidout = pid_controller(bulk1_u[4], pid_parameter1, bulk1_error)
    #     # bulk1_u[4] = pidout
    #     #
    #     # # 更新误差
    #     # bulk1_error[2] = bulk1_error[1]
    #     # bulk1_error[1] = bulk1_error[0]
    #
    #     bulk2_error[0] = T_aim2 - Tr_2
    #     pidout = pid_controller(bulk2_u[2], pid_parameter2, bulk2_error)
    #     bulk2_u[2] = pidout
    #
    #     # 更新误差
    #     bulk2_error[2] = bulk2_error[1]
    #     bulk2_error[1] = bulk2_error[0]
    #     F1out,res1 = reactor1.Flowout(init_state1,bulk1_u)
    #
    #     sol2 = solve_ivp(lambda t, state: reactor2.step(state, bulk2_u,F1out), [t0, t0 + ts], init_state2, method='BDF')
    #
    #     t = sol2.t.T
    #     state = sol2.y.T
    #     # 更新初始状态
    #     init_state2 = state[-1]
    #
    #     initial_state[35:70] = init_state2
    #     state_result[i, :] = initial_state
    #     # result[i, :] = model.result(initial_state)
    #     t0 = t[-1]
    # print(initial_state[35:70])



