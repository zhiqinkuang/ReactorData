import numpy as np
from math import log, log10
from numpy import logspace
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


class Reactor3():
    def __init__(self, Df3, Mp, MH2, Vcr3, A_3, rhou_p, rhouc, rhoucw, E, Ed, rhouM1, rhouM2, rhouM3, K3, R, deltaHR,
                 Ti, Tcwin_3, Tin_3, Cpp, Cpcw, a, b, c, Vr3, MC, MCO, KaA, KaM, bulk3_u, init_state, kp3, ktr3, kd3,
                 ktM3, Fout):
        self.Df3 = Df3
        self.Mp = Mp
        self.MH2 = MH2
        self.MC = MC
        self.MCO = MCO
        self.Vr3 = Vr3
        self.Vcr3 = Vcr3
        self.A_3 = A_3
        self.E = E
        self.Ed = Ed
        self.rhou_p = rhou_p
        self.rhouc = rhouc
        self.rhoucw = rhoucw
        self.K3 = K3
        self.R = R
        self.rhouM1 = rhouM1
        self.rhouM2 = rhouM2
        self.rhouM3 = rhouM3
        self.deltaHR = deltaHR
        self.Ti = Ti
        self.Cpp = Cpp
        self.Cpcw = Cpcw
        self.a = a
        self.b = b
        self.c = c
        self.Tin_3= Tin_3
        self.Tcwin_3 = Tcwin_3
        self.KaM = KaM
        self.KaA = KaA
        self.rhouin = -self.rhouM1 + self.rhouM2 * (self.Tin_3 + 273.13) - self.rhouM3 * (self.Tin_3 + 273.13) ** 2
        self.state_load(init_state)
        self.kp3 = kp3
        self.ktr3 = ktr3
        self.kd3 = kd3
        self.ktM3 = ktM3
        self.flowIn(bulk3_u, Fout)
        self.params(kp3, ktr3, kd3, ktM3)
        self.m1 = 0.1185
        self.m2 = 0.3301
        self.m3 = 0.3702
        self.m4 = 0.1812
        self.r = np.logspace(0, 6, 714)
        self.MW = self.Mp * self.r

    # 加载状态
    def state_load(self, state):
        self.CM_3 = state[0]
        self.CH2_3 = state[1]
        self.CC_3 = state[2]
        self.CCO_3 = state[3]
        self.P30_1 = state[4]
        self.P30_2 = state[5]
        self.P30_3 = state[6]
        self.P30_4 = state[7]
        self.a10_3 = state[8]
        self.a11_3 = state[9]
        self.a12_3 = state[10]
        self.d10_3 = state[11]
        self.d11_3 = state[12]
        self.d12_3 = state[13]
        self.a20_3 = state[14]
        self.a21_3 = state[15]
        self.a22_3 = state[16]
        self.d20_3 = state[17]
        self.d21_3 = state[18]
        self.d22_3 = state[19]
        self.a30_3 = state[20]
        self.a31_3 = state[21]
        self.a32_3 = state[22]
        self.d30_3 = state[23]
        self.d31_3 = state[24]
        self.d32_3 = state[25]
        self.a40_3 = state[26]
        self.a41_3 = state[27]
        self.a42_3 = state[28]
        self.d40_3 = state[29]
        self.d41_3 = state[30]
        self.d42_3 = state[31]
        self.VM_3 = state[32]
        self.Tr_3 = state[33]
        self.Tcw_3 = state[34]

    # 设置输入数据
    def flowIn(self, bulk3_u, Fout):
        self.CM_2out = Fout[0]
        self.CH2_2out = Fout[1]
        self.CC_2out = Fout[2]
        self.CCO_2out = Fout[3]
        self.P20_1out = Fout[4]
        self.P20_2out = Fout[5]
        self.P20_3out = Fout[6]
        self.P20_4out = Fout[7]
        self.a10_2out = Fout[8]
        self.a11_2out = Fout[9]
        self.a12_2out = Fout[10]
        self.d10_2out = Fout[11]
        self.d11_2out = Fout[12]
        self.d12_2out = Fout[13]
        self.a20_2out = Fout[14]
        self.a21_2out = Fout[15]
        self.a22_2out = Fout[16]
        self.d20_2out = Fout[17]
        self.d21_2out = Fout[18]
        self.d22_2out = Fout[19]
        self.a30_2out = Fout[20]
        self.a31_2out = Fout[21]
        self.a32_2out = Fout[22]
        self.d30_2out = Fout[23]
        self.d31_2out = Fout[24]
        self.d32_2out = Fout[25]
        self.a40_2out = Fout[26]
        self.a41_2out = Fout[27]
        self.a42_2out = Fout[28]
        self.d40_2out = Fout[29]
        self.d41_2out = Fout[30]
        self.d42_2out = Fout[31]
        self.Fout2_out = Fout[32]
        self.Qout2_out = Fout[33]
        self.omiga_out2 = Fout[34]
        # 单体流率
        self.FM3 = bulk3_u[0]
        # 氢气流率
        self.FH2_3 = bulk3_u[1]
        # 冷却水流率
        self.Fcwin3 = bulk3_u[2]
        self.Fin3 = self.FM3 + self.FH2_3 + self.Fout2_out

    # 设置动力学参数输入是一个3个4维输入,也是要估计的值
    def params(self, kp3, ktr3, kd3, ktM3):
        kp31 = kp3[0]
        kp32 = kp3[1]
        kp33 = kp3[2]
        kp34 = kp3[3]
        ktr31 = ktr3[0]
        ktr32 = ktr3[1]
        ktr33 = ktr3[2]
        ktr34 = ktr3[3]
        kd31 = kd3[0]
        kd32 = kd3[1]
        kd33 = kd3[2]
        kd34 = kd3[3]
        self.ktM31 = ktM3[0]
        self.ktM32 = ktM3[1]
        self.ktM33 = ktM3[2]
        self.ktM34 = ktM3[3]
        # 反应器1四个位点kp
        self.kp1_31 = kp31 * np.exp(-self.E / (self.R * (self.Tr_3 + 237.13)))
        self.kp1_32 = kp32 * np.exp(-self.E / (self.R * (self.Tr_3 + 237.13)))
        self.kp1_33 = kp33 * np.exp(-self.E / (self.R * (self.Tr_3 + 237.13)))
        self.kp1_34 = kp34 * np.exp(-self.E / (self.R * (self.Tr_3 + 237.13)))
        # 反应器1四个位点的ktr
        self.ktr1_31 = ktr31 * np.exp(-self.E / (self.R * (self.Tr_3 + 237.13)))
        self.ktr1_32 = ktr32 * np.exp(-self.E / (self.R * (self.Tr_3 + 237.13)))
        self.ktr1_33 = ktr33 * np.exp(-self.E / (self.R * (self.Tr_3 + 237.13)))
        self.ktr1_34 = ktr34 * np.exp(-self.E / (self.R * (self.Tr_3 + 237.13)))
        # 反应器1四个位点的kd
        self.kd1_31 = kd31 * np.exp(-self.Ed / (self.R * (self.Tr_3 + 237.13)))
        self.kd1_32 = kd32 * np.exp(-self.Ed / (self.R * (self.Tr_3 + 237.13)))
        self.kd1_33 = kd33 * np.exp(-self.Ed / (self.R * (self.Tr_3 + 237.13)))
        self.kd1_34 = kd34 * np.exp(-self.Ed / (self.R * (self.Tr_3 + 237.13)))

        # 聚合速率
        self.Rp_3 = self.kp1_31 * self.CM_3 * self.P30_1 + self.kp1_32 * self.CM_3 * self.P30_2 + self.kp1_33 * self.CM_3 * self.P30_3 + self.kp1_34 * self.CM_3 * self.P30_4 + self.kp1_31 * self.CM_3 * self.a10_3 + self.kp1_32 * self.CM_3 * self.a20_3 + self.kp1_33 * self.CM_3 * self.a30_3 + self.kp1_34 * self.CM_3 * self.a40_3
        self.omiga_PR3 = (self.Rp_3 * self.Mp * self.Vr3 + self.Fout2_out * self.omiga_out2) / self.Fin3  # 固含量omiga

        # 链转移速率
        self.Rtr_3 = -(self.ktr1_31 * self.a10_3) * self.CH2_3 ** 0.5 - (
                self.ktr1_32 * self.a20_3) * self.CH2_3 ** 0.5 - (self.ktr1_33 * self.a30_3) * self.CH2_3 ** 0.5 - (
                             self.ktr1_34 * self.a40_3) * self.CH2_3 ** 0.5
        self.KT31 = self.ktr1_31 * self.CH2_3 ** 0.5 + self.ktM31 * self.CM_3
        self.KT32 = self.ktr1_32 * self.CH2_3 ** 0.5 + self.ktM32 * self.CM_3
        self.KT33 = self.ktr1_33 * self.CH2_3 ** 0.5 + self.ktM33 * self.CM_3
        self.KT34 = self.ktr1_34 * self.CH2_3 ** 0.5 + self.ktM34 * self.CM_3

        # 链失活速率
        self.Rd3_1 = -self.kd1_31 * self.P30_1
        self.Rd3_2 = -self.kd1_32 * self.P30_2
        self.Rd3_3 = -self.kd1_33 * self.P30_3
        self.Rd3_4 = -self.kd1_34 * self.P30_4

        # 预聚反应器液相丙烯密度 rhouM
        self.rhouM_3 = -self.rhouM1 + self.rhouM2 * (self.Tr_3 + 273.13) - self.rhouM3 * (self.Tr_3 + 273.13) ** 2

        # 反应器内物料密度
        self.rhou_R3 = self.rhouM_3 * self.rhou_p / (self.rhou_p * (1 - self.omiga_PR3) + self.rhouM_3 * self.omiga_PR3)

        # 流出反应器物料密度
        self.rhou_out3 = (self.rhouM_3 * self.rhou_p) / (
                self.rhou_p * (1 - self.Df3 * self.omiga_PR3) + self.rhouM_3 * self.Df3 * self.omiga_PR3)

        # 出料液相组分和反应器内组分浓度比
        self.eta3 = (self.rhou_out3 / self.rhou_R3) * ((1 - self.Df3 * self.omiga_PR3) / (1 - self.omiga_PR3))
        # 出料固相组分和反应器内固相组分浓度比
        self.miu3 = (self.rhou_out3 / self.rhou_R3) * self.Df3

        # 聚合反应热
        self.Qr_3 = (-self.deltaHR) * self.Rp_3 * self.Vr3

        # 与反应器冷却水的热交换量
        self.Qc_3 = self.K3 * self.A_3 * (self.Tr_3 - self.Tcw_3)

        # 丙烯进料比热容
        self.Cpin3 = self.a + self.b * (self.Tin_3 + 273.13) + self.c * (self.Tin_3 + 273.13) ** 2

        # 混合物料比热容
        self.Cp_3 = (1 - self.omiga_PR3) * (self.a + self.b * (self.Tr_3 + 273.13) + self.c * (
                self.Tr_3 + 273.13) ** 2) + self.Cpp * self.omiga_PR3
        # 出口流率
        self.Fout3 = (self.Fin3 * (((self.rhouM_3 - self.rhou_p) / self.rhouM_3) * (1 - self.omiga_PR3) - 1) - (self.rhouM_3 - self.rhou_p) * self.Rp_3 * self.Mp * self.VM_3 * (
                              1 / self.rhouM_3 - 1 / self.rhou_p)) / (
                             (self.rhouM_3 - self.rhou_p) / self.rhouM_3 * (1 - self.Df3 * self.omiga_PR3) - 1)
        # 冷却水流量
        self.Qcwin3 = self.Fcwin3 / self.rhoucw
        # 出口流量
        self.V_out3 = self.Fout3 / self.rhou_out3
        self.PR3 = self.Rp_3 * self.Mp * self.Vr3

    # 状态迭代
    def step(self, state, bulk2_u, Fout):
        self.state_load(state)
        self.flowIn(bulk2_u, Fout)
        self.params(self.kp3, self.ktr3, self.kd3, self.ktM3)

        statedot = np.zeros((35,))
        # 反应器2的状态变化
        statedot[0] = (self.FM3 / self.Mp + self.Qout2_out * self.CM_2out - self.eta3 * self.Fout3 / self.rhou_out3 * self.CM_3 - self.Vr3 * self.Rp_3) / self.Vr3
        statedot[1] = (self.FH2_3 / self.MH2 + self.Qout2_out * self.CH2_2out - self.eta3 * (self.Fout3 / self.rhou_out3) * self.CH2_3 - self.Vr3 * (-self.Rtr_3)) / self.Vr3
        statedot[2] = (self.Qout2_out * self.CC_2out - self.miu3 * (self.Fout3 / self.rhou_out3) * self.CC_3) / self.Vr3
        statedot[3] = (self.Qout2_out * self.CCO_2out - self.miu3 * (self.Fout3 / self.rhou_out3) * self.CCO_3) / self.Vr3

        statedot[4] = -self.kp1_31 * self.P30_1 * self.CM_3 + self.KT31 * self.a10_3 + (self.Qout2_out * self.P20_1out - self.eta3 * self.V_out3 * self.P30_1) / self.Vr3 - (-self.Rd3_1)
        statedot[5] = -self.kp1_32 * self.P30_2 * self.CM_3 + self.KT32 * self.a20_3 + (self.Qout2_out * self.P20_2out - self.eta3 * self.V_out3 * self.P30_2) / self.Vr3 - (-self.Rd3_2)
        statedot[6] = -self.kp1_33 * self.P30_3 * self.CM_3 + self.KT33 * self.a30_3 + (self.Qout2_out * self.P20_3out - self.eta3 * self.V_out3 * self.P30_3) / self.Vr3 - (-self.Rd3_3)
        statedot[7] = -self.kp1_34 * self.P30_4 * self.CM_3 + self.KT34 * self.a40_3 + (self.Qout2_out * self.P20_4out - self.eta3 * self.V_out3 * self.P30_4) / self.Vr3 - (-self.Rd3_4)

        statedot[8] = self.kp1_31 * self.P30_1 * self.CM_3 - (self.KT31 + self.kd1_31) * self.a10_3 + (self.Qout2_out * self.a10_2out - self.eta3 * self.V_out3 * self.a10_3) / self.Vr3  # a10
        statedot[9] = self.kp1_31 * self.P30_1 * self.CM_3 - (self.KT31 + self.kd1_31) * self.a11_3 + self.kp1_31 * self.CM_3 * self.a10_3 + (self.Qout2_out * self.a11_2out - self.eta3 * self.V_out3 * self.a11_3) / self.Vr3  # a11
        statedot[10] = self.kp1_31 * self.P30_1 * self.CM_3 - (self.KT31 + self.kd1_31) * self.a12_3 + self.kp1_31 * self.CM_3 * (2 * self.a11_3 + self.a10_3) + (self.Qout2_out * self.a12_2out - self.eta3 * self.V_out3 * self.a12_3) / self.Vr3  # a12
        statedot[11] = (self.KT31 + self.kd1_31) * self.a10_3 + (self.Qout2_out * self.d20_2out - self.eta3 * self.V_out3 * self.d10_3) / self.Vr3
        statedot[12] = (self.KT31 + self.kd1_31) * self.a11_3 + (self.Qout2_out * self.d21_2out - self.eta3 * self.V_out3 * self.d11_3) / self.Vr3
        statedot[13] = (self.KT31 + self.kd1_31) * self.a12_3 + (self.Qout2_out * self.d22_2out - self.eta3 * self.V_out3 * self.d12_3) / self.Vr3

        statedot[14] = self.kp1_32 * self.P30_2 * self.CM_3 - (self.KT32 + self.kd1_32) * self.a20_3 + (self.Qout2_out * self.a20_2out - self.eta3 * self.V_out3 * self.a20_3) / self.Vr3
        statedot[15] = self.kp1_32 * self.P30_2 * self.CM_3 - (self.KT32 + self.kd1_32) * self.a21_3 + self.kp1_32 * self.CM_3 * self.a20_3 + (self.Qout2_out * self.a21_2out - self.eta3 * self.V_out3 * self.a21_3) / self.Vr3
        statedot[16] = self.kp1_32 * self.P30_2 * self.CM_3 - (self.KT32 + self.kd1_32) * self.a22_3 + self.kp1_32 * self.CM_3 * (2 * self.a21_3 + self.a20_3) + (self.Qout2_out * self.a22_2out - self.eta3 * self.V_out3 * self.a22_3) / self.Vr3
        statedot[17] = (self.KT32 + self.kd1_32) * self.a20_3 + (self.Qout2_out * self.d20_2out - self.eta3 * self.V_out3 * self.d20_3) / self.Vr3
        statedot[18] = (self.KT32 + self.kd1_32) * self.a21_3 + (self.Qout2_out * self.d21_2out - self.eta3 * self.V_out3 * self.d21_3) / self.Vr3
        statedot[19] = (self.KT32 + self.kd1_32) * self.a22_3 + (self.Qout2_out * self.d22_2out - self.eta3 * self.V_out3 * self.d22_3) / self.Vr3

        statedot[20] = self.kp1_33 * self.P30_3 * self.CM_3 - (self.KT33 + self.kd1_33) * self.a30_3 + (self.Qout2_out * self.a30_2out - self.eta3 * self.V_out3 * self.a30_3) / self.Vr3
        statedot[21] = self.kp1_33 * self.P30_3 * self.CM_3 - (self.KT33 + self.kd1_33) * self.a31_3 + self.kp1_33 * self.CM_3 * self.a30_3 + (self.Qout2_out * self.a31_2out - self.eta3 * self.V_out3 * self.a31_3) / self.Vr3
        statedot[22] = self.kp1_33 * self.P30_3 * self.CM_3 - (self.KT33 + self.kd1_33) * self.a32_3 + self.kp1_33 * self.CM_3 * (2 * self.a31_3 + self.a30_3) + (self.Qout2_out * self.a32_2out - self.eta3 * self.V_out3 * self.a32_3) / self.Vr3
        statedot[23] = (self.KT33 + self.kd1_33) * self.a30_3 + (self.Qout2_out * self.d30_2out - self.eta3 * self.V_out3 * self.d30_3) / self.Vr3
        statedot[24] = (self.KT33 + self.kd1_33) * self.a31_3 + (self.Qout2_out * self.d31_2out - self.eta3 * self.V_out3 * self.d31_3) / self.Vr3
        statedot[25] = (self.KT33 + self.kd1_33) * self.a32_3 + (self.Qout2_out * self.d32_2out - self.eta3 * self.V_out3 * self.d32_3) / self.Vr3

        statedot[26] = self.kp1_34 * self.P30_4 * self.CM_3 - (self.KT34 + self.kd1_34) * self.a40_3 + (self.Qout2_out * self.a40_2out - self.eta3 * self.V_out3 * self.a40_3) / self.Vr3
        statedot[27] = self.kp1_34 * self.P30_4 * self.CM_3 - (self.KT34 + self.kd1_34) * self.a41_3 + self.kp1_34 * self.CM_3 * self.a40_3 + (self.Qout2_out * self.a41_2out - self.eta3 * self.V_out3 * self.a41_3) / self.Vr3
        statedot[28] = self.kp1_34 * self.P30_4 * self.CM_3 - (self.KT34 + self.kd1_34) * self.a42_3 + self.kp1_34 * self.CM_3 * (2 * self.a41_3 + self.a40_3) + (self.Qout2_out * self.a42_2out - self.eta3 * self.V_out3 * self.a42_3) / self.Vr3
        statedot[29] = (self.KT34 + self.kd1_34) * self.a40_3 + (self.Qout2_out * self.d40_2out - self.eta3 * self.V_out3 * self.d40_3) / self.Vr3
        statedot[30] = (self.KT34 + self.kd1_34) * self.a41_3 + (self.Qout2_out * self.d41_2out - self.eta3 * self.V_out3 * self.d41_3) / self.Vr3
        statedot[31] = (self.KT34 + self.kd1_34) * self.a42_3 + (self.Qout2_out * self.d42_2out - self.eta3 * self.V_out3 * self.d42_3) / self.Vr3

        statedot[32] = (self.Fin3 * (1 - self.omiga_PR3) / self.rhouM_3) - ((self.Fin3 * (1 - self.Df3 * self.omiga_PR3) / self.rhouM_3)) - self.Rp_3 * self.Mp * self.VM_3 * (1 / self.rhouM_3 - 1 / self.rhou_p)
        statedot[33] = (self.Fin3 * (self.Cpin3 * self.Tin_3 - self.Cp_3 * self.Tr_3) - self.Qc_3 + self.Qr_3) / (self.Vr3 * self.rhou_R3 * self.Cp_3)
        statedot[34] = (self.Qcwin3 * (self.Tcwin_3 - self.Tcw_3) / self.Vcr3) + (self.K3 * self.A_3 * (self.Tr_3 - self.Tcw_3) / (self.rhoucw * self.Cpcw * self.Vcr3))

        # 处理更新状态和参数

        return statedot

    def Flowout(self,state,bulk3_u,Fout):
        # 更新状态
        self.state_load(state)
        self.flowIn(bulk3_u, Fout)
        self.params(self.kp3, self.ktr3, self.kd3, self.ktM3)
        self.get_m()

        CM_2out  = self.CM_3 * self.eta3  # 出料单体浓度
        CH2_2out = self.CH2_3 * self.eta3  # 出料氢气浓度
        CC_2out  = self.CC_3  * self.miu3  # 出料催化剂浓度
        CCO_2out = self.CCO_3 * self.miu3  # 出料助催化剂浓度
        P20_1out = self.P30_1 * self.eta3  # 空活性位点浓度
        P20_2out = self.P30_2 * self.eta3  # 空活性位点浓度
        P20_3out = self.P30_3 * self.eta3  # 空活性位点浓度
        P20_4out = self.P30_4 * self.eta3  # 空活性位点浓度

        a10_2out = self.a10_3 * self.eta3  # 位点1活性链0阶矩
        a11_2out = self.a11_3 * self.eta3  # 位点1活性链1阶矩
        a12_2out = self.a12_3 * self.eta3  # 位点1活性链2阶矩
        d10_2out = self.d10_3 * self.eta3  # 位点1死链0阶矩
        d11_2out = self.d11_3 * self.eta3  # 位点1死链1阶矩
        d12_2out = self.d12_3 * self.eta3  # 位点1死链2阶矩

        a20_2out = self.a20_3 * self.eta3  # 位点2活性链0阶矩
        a21_2out = self.a21_3 * self.eta3  # 位点2活性链1阶矩
        a22_2out = self.a22_3 * self.eta3  # 位点2活性链2阶矩
        d20_2out = self.d20_3 * self.eta3  # 位点2死链0阶矩
        d21_2out = self.d21_3 * self.eta3  # 位点2死链1阶矩
        d22_2out = self.d22_3 * self.eta3  # 位点2死链2阶矩

        a30_2out = self.a30_3 * self.eta3  # 位点3活性链0阶矩
        a31_2out = self.a31_3 * self.eta3  # 位点3活性链1阶矩
        a32_2out = self.a32_3 * self.eta3  # 位点3活性链2阶矩
        d30_2out = self.d30_3 * self.eta3  # 位点3死链0阶矩
        d31_2out = self.d31_3 * self.eta3  # 位点3死链1阶矩
        d32_2out = self.d32_3 * self.eta3  # 位点3死链2阶矩

        a40_2out = self.a40_3 * self.eta3  # 位点4活性链0阶矩
        a41_2out = self.a41_3 * self.eta3  # 位点4活性链1阶矩
        a42_2out = self.a42_3 * self.eta3  # 位点4活性链2阶矩
        d40_2out = self.d40_3 * self.eta3  # 位点4死链0阶矩
        d41_2out = self.d41_3 * self.eta3  # 位点4死链1阶矩
        d42_2out = self.d42_3 * self.eta3  # 位点4死链2阶矩
        Fout2_out= self.Fout3
        Qout2_out = self.V_out3
        omiga_out2 = self.omiga_PR3 * self.Df3

        Mn_1 = self.Mp * (self.a11_3 + self.d11_3) / (self.a10_3 + self.d10_3)
        Mn_2 = self.Mp * (self.a21_3 + self.d21_3) / (self.a20_3 + self.d20_3)
        Mn_3 = self.Mp * (self.a31_3 + self.d31_3) / (self.a30_3 + self.d30_3)
        Mn_4 = self.Mp * (self.a41_3 + self.d41_3) / (self.a40_3 + self.d40_3)
        Mn = 1 / (self.m1 / Mn_1 + self.m2 / Mn_2 + self.m3 / Mn_3 + self.m4 / Mn_4)
        Mw = 2 * (self.m1 * Mn_1 + self.m2 * Mn_2 + self.m3 * Mn_3 + self.m4 * Mn_4)
        PDI = Mw / Mn
        tao = 1 / Mn
        tao_1 = 1 / Mn_1
        tao_2 = 1 / Mn_2
        tao_3 = 1 / Mn_3
        tao_4 = 1 / Mn_4
        result = np.zeros(11)
        result[0] = Mn
        result[1] = Mw
        result[2] = PDI
        result[3] = tao
        result[4] = tao_1
        result[5] = tao_2
        result[6] = tao_3
        result[7] = tao_4
        result[8] = self.Tr_3
        result[9] = self.PR3
        result[10] = omiga_out2

        # 输出状态
        Fout = np.zeros((35,))
        Fout[0] = CM_2out
        Fout[1] = CH2_2out
        Fout[2] = CC_2out
        Fout[3] = CCO_2out
        Fout[4] = P20_1out
        Fout[5] = P20_2out
        Fout[6] = P20_3out
        Fout[7] = P20_4out
        Fout[8] = a10_2out
        Fout[9] = a11_2out
        Fout[10] = a12_2out
        Fout[11] = d10_2out
        Fout[12] = d11_2out
        Fout[13] = d12_2out
        Fout[14] = a20_2out
        Fout[15] = a21_2out
        Fout[16] = a22_2out
        Fout[17] = d20_2out
        Fout[18] = d21_2out
        Fout[19] = d22_2out
        Fout[20] = a30_2out
        Fout[21] = a31_2out
        Fout[22] = a32_2out
        Fout[23] = d30_2out
        Fout[24] = d31_2out
        Fout[25] = d32_2out
        Fout[26] = a40_2out
        Fout[27] = a41_2out
        Fout[28] = a42_2out
        Fout[29] = d40_2out
        Fout[30] = d41_2out
        Fout[31] = d42_2out
        Fout[32] = Fout2_out
        Fout[33] = Qout2_out
        Fout[34] = omiga_out2

        return Fout, result
    def get_m(self):
        Rp3_1 = self.kp1_31*self.CM_3*self.P30_1+self.kp1_31 * self.CM_3 * self.a10_3
        Rp3_2 = self.kp1_32*self.CM_3*self.P30_2+self.kp1_32 * self.CM_3 * self.a20_3
        Rp3_3 = self.kp1_33*self.CM_3*self.P30_3+self.kp1_33 * self.CM_3 * self.a30_3
        Rp3_4 = self.kp1_34*self.CM_3*self.P30_4+self.kp1_34 * self.CM_3 * self.a40_3
        self.m1 = Rp3_1 / self.Rp_3
        self.m2 = Rp3_2 / self.Rp_3
        self.m3 = Rp3_3 / self.Rp_3
        self.m4 = Rp3_4 / self.Rp_3


    def get_plot_result(self, result):
        Mn = result[:, 0]
        Mw = result[:, 1]
        tao_1 = result[-1, 4]
        tao_2 = result[-1, 5]
        tao_3 = result[-1, 6]
        tao_4 = result[-1, 7]
        PR = result[:, 9]
        W_1 = 2.3026 * self.MW * self.MW * tao_1 * tao_1 * np.exp(-self.MW * tao_1) * self.m1
        W_2 = 2.3026 * self.MW * self.MW * tao_2 * tao_2 * np.exp(-self.MW * tao_2) * self.m2
        W_3 = 2.3026 * self.MW * self.MW * tao_3 * tao_3 * np.exp(-self.MW * tao_3) * self.m3
        W_4 = 2.3026 * self.MW * self.MW * tao_4 * tao_4 * np.exp(-self.MW * tao_4) * self.m4
        W = W_1 + W_2 + W_3 + W_4

        return Mn, Mw, PR, W, W_1, W_2, W_3, W_4

    # 显示结果
    def plot_result(self, time, result):
        Mn = result[:, 0]
        Mw = result[:, 1]
        PDI = result[:, 2]
        tao = result[-1, 3]
        tao_1 = result[-1, 4]
        tao_2 = result[-1, 5]
        tao_3 = result[-1, 6]
        tao_4 = result[-1, 7]
        Tr = result[:, 8]
        PR = result[:, 9]
        omiga_out = result[:, 10]

        plt.rcParams['font.sans-serif'] = ['SimHei']  # 显示中文
        plt.figure(1)
        plt.plot(time, Tr)
        plt.title('反应器3温度')
        plt.xlabel('Time/h')
        plt.ylabel('T/C')
        plt.ylim(50, 80)
        plt.tight_layout()
        plt.show()
        plt.figure(2)
        plt.plot(time, PR)
        plt.title('反应器3产量')
        plt.xlabel('Time/h')
        plt.ylabel('PR/kg')
        plt.ylim(8000, 9000)
        plt.tight_layout()
        plt.show()
        plt.figure(3)
        plt.plot(time, omiga_out)
        plt.title('反应器3固含率')
        plt.ylim(0.3, 0.7)
        plt.xlabel('Time/h')
        plt.ylabel('固含率')
        plt.tight_layout()
        plt.show()
        plt.figure(4)
        plt.plot(time, Mn)
        plt.title('反应器3数均分子量')
        plt.xlabel('Time/h')
        plt.ylabel('数均分子量')
        plt.ylim(4.1e4, 5.3e4)
        plt.tight_layout()
        plt.show()
        plt.figure(5)
        plt.plot(time, Mw)
        plt.title('反应器3重均分子量')
        plt.xlabel('Time/h')
        plt.ylabel('重均分子量')
        plt.ylim(190000, 260000)
        plt.tight_layout()
        plt.show()
        plt.figure(6)
        plt.plot(time, PDI)
        plt.title('反应器3分散性指数')
        plt.xlabel('Time/h')
        plt.ylabel('分散性指数')
        plt.ylim(3, 8)
        plt.tight_layout()
        plt.show()
        W_1 = 2.3026 * self.MW * self.MW * tao_1 * tao_1 * np.exp(-self.MW * tao_1) * self.m1
        W_2 = 2.3026 * self.MW * self.MW * tao_2 * tao_2 * np.exp(-self.MW * tao_2) * self.m2
        W_3 = 2.3026 * self.MW * self.MW * tao_3 * tao_3 * np.exp(-self.MW * tao_3) * self.m3
        W_4 = 2.3026 * self.MW * self.MW * tao_4 * tao_4 * np.exp(-self.MW * tao_4) * self.m4
        W = W_1 + W_2 + W_3 + W_4
        S = np.log10(self.MW)
        plt.figure(7)
        plt.semilogx(S, W)
        plt.plot(S, W_1)
        plt.plot(S, W_2)
        plt.plot(S, W_3)
        plt.plot(S, W_4)
        plt.title('反应器3分子量分布')
        plt.show()

        return Mn, Mw, PR, W, W_1, W_2, W_3, W_4
