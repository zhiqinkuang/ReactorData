import numpy as np
from math import log, log10
from numpy import logspace
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


class Reactor2():
    def __init__(self, Df2, Mp, MH2, Vcr2, A_2, rhou_p, rhouc, rhoucw, E, Ed, rhouM1, rhouM2, rhouM3, K2, R, deltaHR,
                 Ti, Tcwin_2, Tin_2, Cpp, Cpcw, a, b, c, Vr2, MC, MCO, KaA, KaM, bulk2_u, init_state, kp2, ktr2, kd2,
                 ktM2, Fout):
        self.Df2 = Df2
        self.Mp = Mp
        self.MH2 = MH2
        self.MC = MC
        self.MCO = MCO
        self.Vr2 = Vr2
        self.Vcr2 = Vcr2
        self.A_2 = A_2
        self.E = E
        self.Ed = Ed
        self.rhou_p = rhou_p
        self.rhouc = rhouc
        self.rhoucw = rhoucw
        self.K2 = K2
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
        self.Tin_2 = Tin_2
        self.Tcwin_2 = Tcwin_2
        self.KaM = KaM
        self.KaA = KaA
        self.rhouin = -self.rhouM1 + self.rhouM2 * (self.Tin_2 + 273.13) - self.rhouM3 * (self.Tin_2 + 273.13) ** 2
        self.state_load(init_state)
        self.kp2 = kp2
        self.ktr2 = ktr2
        self.kd2 = kd2
        self.ktM2 = ktM2
        self.flowIn(bulk2_u, Fout)
        self.params(kp2, ktr2, kd2, ktM2)
        self.m1 = 0.1185
        self.m2 = 0.3301
        self.m3 = 0.3702
        self.m4 = 0.1812
        self.r = np.logspace(0, 6, 714)
        self.MW = self.Mp * self.r

    # 加载状态
    def state_load(self, state):
        self.CM_2 = state[0]
        self.CH2_2 = state[1]
        self.CC_2 = state[2]
        self.CCO_2 = state[3]
        self.P20_1 = state[4]
        self.P20_2 = state[5]
        self.P20_3 = state[6]
        self.P20_4 = state[7]
        self.a10_2 = state[8]
        self.a11_2 = state[9]
        self.a12_2 = state[10]
        self.d10_2 = state[11]
        self.d11_2 = state[12]
        self.d12_2 = state[13]
        self.a20_2 = state[14]
        self.a21_2 = state[15]
        self.a22_2 = state[16]
        self.d20_2 = state[17]
        self.d21_2 = state[18]
        self.d22_2 = state[19]
        self.a30_2 = state[20]
        self.a31_2 = state[21]
        self.a32_2 = state[22]
        self.d30_2 = state[23]
        self.d31_2 = state[24]
        self.d32_2 = state[25]
        self.a40_2 = state[26]
        self.a41_2 = state[27]
        self.a42_2 = state[28]
        self.d40_2 = state[29]
        self.d41_2 = state[30]
        self.d42_2 = state[31]
        self.VM_2 = state[32]
        self.Tr_2 = state[33]
        self.Tcw_2 = state[34]

    # 设置输入数据
    def flowIn(self, bulk2_u, Fout):
        self.CM_1out = Fout[0]
        self.CH2_1out = Fout[1]
        self.CC_1out = Fout[2]
        self.CCO_1out = Fout[3]
        self.P10_1out = Fout[4]
        self.P10_2out = Fout[5]
        self.P10_3out = Fout[6]
        self.P10_4out = Fout[7]
        self.a10_1out = Fout[8]
        self.a11_1out = Fout[9]
        self.a12_1out = Fout[10]
        self.d10_1out = Fout[11]
        self.d11_1out = Fout[12]
        self.d12_1out = Fout[13]
        self.a20_1out = Fout[14]
        self.a21_1out = Fout[15]
        self.a22_1out = Fout[16]
        self.d20_1out = Fout[17]
        self.d21_1out = Fout[18]
        self.d22_1out = Fout[19]
        self.a30_1out = Fout[20]
        self.a31_1out = Fout[21]
        self.a32_1out = Fout[22]
        self.d30_1out = Fout[23]
        self.d31_1out = Fout[24]
        self.d32_1out = Fout[25]
        self.a40_1out = Fout[26]
        self.a41_1out = Fout[27]
        self.a42_1out = Fout[28]
        self.d40_1out = Fout[29]
        self.d41_1out = Fout[30]
        self.d42_1out = Fout[31]
        self.Fout1_out = Fout[32]
        self.Qout1_out = Fout[33]
        self.omiga_out1 = Fout[34]
        # 单体流率
        self.FM2 = bulk2_u[0]
        # 氢气流率
        self.FH2_2 = bulk2_u[1]
        # 冷却水流率
        self.Fcwin2 = bulk2_u[2]
        self.Fin2 = self.FM2 + self.FH2_2 + self.Fout1_out

    # 设置动力学参数输入是一个3个4维输入,也是要估计的值
    def params(self, kp2, ktr2, kd2, ktM2):
        kp21 = kp2[0]
        kp22 = kp2[1]
        kp23 = kp2[2]
        kp24 = kp2[3]
        ktr21 = ktr2[0]
        ktr22 = ktr2[1]
        ktr23 = ktr2[2]
        ktr24 = ktr2[3]
        kd21 = kd2[0]
        kd22 = kd2[1]
        kd23 = kd2[2]
        kd24 = kd2[3]
        self.ktM21 = ktM2[0]
        self.ktM22 = ktM2[1]
        self.ktM23 = ktM2[2]
        self.ktM24 = ktM2[3]
        # 反应器1四个位点kp
        self.kp1_21 = kp21 * np.exp(-self.E / (self.R * (self.Tr_2 + 237.13)))
        self.kp1_22 = kp22 * np.exp(-self.E / (self.R * (self.Tr_2 + 237.13)))
        self.kp1_23 = kp23 * np.exp(-self.E / (self.R * (self.Tr_2 + 237.13)))
        self.kp1_24 = kp24 * np.exp(-self.E / (self.R * (self.Tr_2 + 237.13)))
        # 反应器1四个位点的ktr
        self.ktr1_21 = ktr21 * np.exp(-self.E / (self.R * (self.Tr_2 + 237.13)))
        self.ktr1_22 = ktr22 * np.exp(-self.E / (self.R * (self.Tr_2 + 237.13)))
        self.ktr1_23 = ktr23 * np.exp(-self.E / (self.R * (self.Tr_2 + 237.13)))
        self.ktr1_24 = ktr24 * np.exp(-self.E / (self.R * (self.Tr_2 + 237.13)))
        # 反应器1四个位点的kd
        self.kd1_21 = kd21 * np.exp(-self.Ed / (self.R * (self.Tr_2 + 237.13)))
        self.kd1_22 = kd22 * np.exp(-self.Ed / (self.R * (self.Tr_2 + 237.13)))
        self.kd1_23 = kd23 * np.exp(-self.Ed / (self.R * (self.Tr_2 + 237.13)))
        self.kd1_24 = kd24 * np.exp(-self.Ed / (self.R * (self.Tr_2 + 237.13)))

        # 聚合速率
        self.Rp_2 = self.kp1_21 * self.CM_2 * self.P20_1 + self.kp1_22 * self.CM_2 * self.P20_2 + self.kp1_23 * self.CM_2 * self.P20_3 + self.kp1_24 * self.CM_2 * self.P20_4 + self.kp1_21 * self.CM_2 * self.a10_2 + self.kp1_22 * self.CM_2 * self.a20_2 + self.kp1_23 * self.CM_2 * self.a30_2 + self.kp1_24 * self.CM_2 * self.a40_2
        self.omiga_PR2 = (self.Rp_2 * self.Mp * self.Vr2 + self.Fout1_out * self.omiga_out1) / self.Fin2  # 固含量omiga

        # 链转移速率
        self.Rtr_2 = -(self.ktr1_21 * self.a10_2) * self.CH2_2 ** 0.5 - (
                self.ktr1_22 * self.a20_2) * self.CH2_2 ** 0.5 - (self.ktr1_23 * self.a30_2) * self.CH2_2 ** 0.5 - (
                             self.ktr1_24 * self.a40_2) * self.CH2_2 ** 0.5
        self.KT21 = self.ktr1_21 * self.CH2_2 ** 0.5 + self.ktM21 * self.CM_2
        self.KT22 = self.ktr1_22 * self.CH2_2 ** 0.5 + self.ktM22 * self.CM_2
        self.KT23 = self.ktr1_23 * self.CH2_2 ** 0.5 + self.ktM23 * self.CM_2
        self.KT24 = self.ktr1_24 * self.CH2_2 ** 0.5 + self.ktM24 * self.CM_2

        # 链失活速率
        self.Rd2_1 = -self.kd1_21 * self.P20_1
        self.Rd2_2 = -self.kd1_22 * self.P20_2
        self.Rd2_3 = -self.kd1_23 * self.P20_3
        self.Rd2_4 = -self.kd1_24 * self.P20_4

        # 预聚反应器液相丙烯密度 rhouM
        self.rhouM_2 = -self.rhouM1 + self.rhouM2 * (self.Tr_2 + 273.13) - self.rhouM3 * (self.Tr_2 + 273.13) ** 2

        # 反应器内物料密度
        self.rhou_R2 = self.rhouM_2 * self.rhou_p / (self.rhou_p * (1 - self.omiga_PR2) + self.rhouM_2 * self.omiga_PR2)

        # 流出反应器物料密度
        self.rhou_out2 = (self.rhouM_2 * self.rhou_p) / (
                self.rhou_p * (1 - self.Df2 * self.omiga_PR2) + self.rhouM_2 * self.Df2 * self.omiga_PR2)

        # 出料液相组分和反应器内组分浓度比
        self.eta2 = (self.rhou_out2 / self.rhou_R2) * ((1 - self.Df2 * self.omiga_PR2) / (1 - self.omiga_PR2))
        # 出料固相组分和反应器内固相组分浓度比
        self.miu2 = (self.rhou_out2 / self.rhou_R2) * self.Df2

        # 聚合反应热
        self.Qr_2 = (-self.deltaHR) * self.Rp_2 * self.Vr2

        # 与反应器冷却水的热交换量
        self.Qc_2 = self.K2 * self.A_2 * (self.Tr_2 - self.Tcw_2)

        # 丙烯进料比热容
        self.Cpin2 = self.a + self.b * (self.Tin_2 + 273.13) + self.c * (self.Tin_2 + 273.13) ** 2

        # 混合物料比热容
        self.Cp_2 = (1 - self.omiga_PR2) * (self.a + self.b * (self.Tr_2 + 273.13) + self.c * (
                self.Tr_2 + 273.13) ** 2) + self.Cpp * self.omiga_PR2
        # 出口流率
        self.Fout2 = (self.Fin2 * (((self.rhouM_2 - self.rhou_p) / self.rhouM_2) * (1 - self.omiga_PR2) - 1) - (self.rhouM_2 - self.rhou_p) * self.Rp_2 * self.Mp * self.VM_2 * (
                              1 / self.rhouM_2 - 1 / self.rhou_p)) / (
                             (self.rhouM_2 - self.rhou_p) / self.rhouM_2 * (1 - self.Df2 * self.omiga_PR2) - 1)
        # 冷却水流量
        self.Qcwin2 = self.Fcwin2 / self.rhoucw
        # 出口流量
        self.V_out2 = self.Fout2 / self.rhou_out2
        self.PR2 = self.Rp_2 * self.Mp * self.Vr2

    # 状态迭代
    def step(self, state, bulk2_u, Fout):
        self.state_load(state)
        self.flowIn(bulk2_u, Fout)
        self.params(self.kp2, self.ktr2, self.kd2, self.ktM2)

        statedot = np.zeros((35,))
        # 反应器2的状态变化
        statedot[0] = (self.FM2 / self.Mp + self.Qout1_out * self.CM_1out - self.eta2 * self.Fout2 / self.rhou_out2 * self.CM_2 - self.Vr2 * self.Rp_2) / self.Vr2
        statedot[1] = (self.FH2_2 / self.MH2 + self.Qout1_out * self.CH2_1out - self.eta2 * (self.Fout2 / self.rhou_out2) * self.CH2_2 - self.Vr2 * (-self.Rtr_2)) / self.Vr2
        statedot[2] = (self.Qout1_out * self.CC_1out - self.miu2 * (self.Fout2 / self.rhou_out2) * self.CC_2) / self.Vr2
        statedot[3] = (self.Qout1_out * self.CCO_1out - self.miu2 * (self.Fout2 / self.rhou_out2) * self.CCO_2) / self.Vr2

        statedot[4] = -self.kp1_21 * self.P20_1 * self.CM_2 + self.KT21 * self.a10_2 + (self.Qout1_out * self.P10_1out - self.eta2 * self.V_out2 * self.P20_1) / self.Vr2 - (-self.Rd2_1)
        statedot[5] = -self.kp1_22 * self.P20_2 * self.CM_2 + self.KT22 * self.a20_2 + (self.Qout1_out * self.P10_2out - self.eta2 * self.V_out2 * self.P20_2) / self.Vr2 - (-self.Rd2_2)
        statedot[6] = -self.kp1_23 * self.P20_3 * self.CM_2 + self.KT23 * self.a30_2 + (self.Qout1_out * self.P10_3out - self.eta2 * self.V_out2 * self.P20_3) / self.Vr2 - (-self.Rd2_3)
        statedot[7] = -self.kp1_24 * self.P20_4 * self.CM_2 + self.KT24 * self.a40_2 + (self.Qout1_out * self.P10_4out - self.eta2 * self.V_out2 * self.P20_4) / self.Vr2 - (-self.Rd2_4)

        statedot[8] = self.kp1_21 * self.P20_1 * self.CM_2 - (self.KT21 + self.kd1_21) * self.a10_2 + (self.Qout1_out * self.a10_1out - self.eta2 * self.V_out2 * self.a10_2) / self.Vr2  # a10
        statedot[9] = self.kp1_21 * self.P20_1 * self.CM_2 - (self.KT21 + self.kd1_21) * self.a11_2 + self.kp1_21 * self.CM_2 * self.a10_2 + (self.Qout1_out * self.a11_1out - self.eta2 * self.V_out2 * self.a11_2) / self.Vr2  # a11
        statedot[10] = self.kp1_21 * self.P20_1 * self.CM_2 - (self.KT21 + self.kd1_21) * self.a12_2 + self.kp1_21 * self.CM_2 * (2 * self.a11_2 + self.a10_2) + (self.Qout1_out * self.a12_1out - self.eta2 * self.V_out2 * self.a12_2) / self.Vr2  # a12
        statedot[11] = (self.KT21 + self.kd1_21) * self.a10_2 + (self.Qout1_out * self.d10_1out - self.eta2 * self.V_out2 * self.d10_2) / self.Vr2
        statedot[12] = (self.KT21 + self.kd1_21) * self.a11_2 + (self.Qout1_out * self.d11_1out - self.eta2 * self.V_out2 * self.d11_2) / self.Vr2
        statedot[13] = (self.KT21 + self.kd1_21) * self.a12_2 + (self.Qout1_out * self.d12_1out - self.eta2 * self.V_out2 * self.d12_2) / self.Vr2

        statedot[14] = self.kp1_22 * self.P20_2 * self.CM_2 - (self.KT22 + self.kd1_22) * self.a20_2 + (self.Qout1_out * self.a20_1out - self.eta2 * self.V_out2 * self.a20_2) / self.Vr2
        statedot[15] = self.kp1_22 * self.P20_2 * self.CM_2 - (self.KT22 + self.kd1_22) * self.a21_2 + self.kp1_22 * self.CM_2 * self.a20_2 + (self.Qout1_out * self.a21_1out - self.eta2 * self.V_out2 * self.a21_2) / self.Vr2
        statedot[16] = self.kp1_22 * self.P20_2 * self.CM_2 - (self.KT22 + self.kd1_22) * self.a22_2 + self.kp1_22 * self.CM_2 * (2 * self.a21_2 + self.a20_2) + (self.Qout1_out * self.a22_1out - self.eta2 * self.V_out2 * self.a22_2) / self.Vr2
        statedot[17] = (self.KT22 + self.kd1_22) * self.a20_2 + (self.Qout1_out * self.d20_1out - self.eta2 * self.V_out2 * self.d20_2) / self.Vr2
        statedot[18] = (self.KT22 + self.kd1_22) * self.a21_2 + (self.Qout1_out * self.d21_1out - self.eta2 * self.V_out2 * self.d21_2) / self.Vr2
        statedot[19] = (self.KT22 + self.kd1_22) * self.a22_2 + (self.Qout1_out * self.d22_1out - self.eta2 * self.V_out2 * self.d22_2) / self.Vr2

        statedot[20] = self.kp1_23 * self.P20_3 * self.CM_2 - (self.KT23 + self.kd1_23) * self.a30_2 + (self.Qout1_out * self.a30_1out - self.eta2 * self.V_out2 * self.a30_2) / self.Vr2
        statedot[21] = self.kp1_23 * self.P20_3 * self.CM_2 - (self.KT23 + self.kd1_23) * self.a31_2 + self.kp1_23 * self.CM_2 * self.a30_2 + (self.Qout1_out * self.a31_1out - self.eta2 * self.V_out2 * self.a31_2) / self.Vr2
        statedot[22] = self.kp1_23 * self.P20_3 * self.CM_2 - (self.KT23 + self.kd1_23) * self.a32_2 + self.kp1_23 * self.CM_2 * (2 * self.a31_2 + self.a30_2) + (self.Qout1_out * self.a32_1out - self.eta2 * self.V_out2 * self.a32_2) / self.Vr2
        statedot[23] = (self.KT23 + self.kd1_23) * self.a30_2 + (self.Qout1_out * self.d30_1out - self.eta2 * self.V_out2 * self.d30_2) / self.Vr2
        statedot[24] = (self.KT23 + self.kd1_23) * self.a31_2 + (self.Qout1_out * self.d31_1out - self.eta2 * self.V_out2 * self.d31_2) / self.Vr2
        statedot[25] = (self.KT23 + self.kd1_23) * self.a32_2 + (self.Qout1_out * self.d32_1out - self.eta2 * self.V_out2 * self.d32_2) / self.Vr2

        statedot[26] = self.kp1_24 * self.P20_4 * self.CM_2 - (self.KT24 + self.kd1_24) * self.a40_2 + (self.Qout1_out * self.a40_1out - self.eta2 * self.V_out2 * self.a40_2) / self.Vr2
        statedot[27] = self.kp1_24 * self.P20_4 * self.CM_2 - (self.KT24 + self.kd1_24) * self.a41_2 + self.kp1_24 * self.CM_2 * self.a40_2 + (self.Qout1_out * self.a41_1out - self.eta2 * self.V_out2 * self.a41_2) / self.Vr2
        statedot[28] = self.kp1_24 * self.P20_4 * self.CM_2 - (self.KT24 + self.kd1_24) * self.a42_2 + self.kp1_24 * self.CM_2 * (2 * self.a41_2 + self.a40_2) + (self.Qout1_out * self.a42_1out - self.eta2 * self.V_out2 * self.a42_2) / self.Vr2
        statedot[29] = (self.KT24 + self.kd1_24) * self.a40_2 + (self.Qout1_out * self.d40_1out - self.eta2 * self.V_out2 * self.d40_2) / self.Vr2
        statedot[30] = (self.KT24 + self.kd1_24) * self.a41_2 + (self.Qout1_out * self.d41_1out - self.eta2 * self.V_out2 * self.d41_2) / self.Vr2
        statedot[31] = (self.KT24 + self.kd1_24) * self.a42_2 + (self.Qout1_out * self.d42_1out - self.eta2 * self.V_out2 * self.d42_2) / self.Vr2

        statedot[32] = (self.Fin2 * (1 - self.omiga_PR2) / self.rhouM_2) - ((self.Fin2 * (1 - self.Df2 * self.omiga_PR2) / self.rhouM_2)) - self.Rp_2 * self.Mp * self.VM_2 * (1 / self.rhouM_2 - 1 / self.rhou_p)
        statedot[33] = (self.Fin2 * (self.Cpin2 * self.Tin_2 - self.Cp_2 * self.Tr_2) - self.Qc_2 + self.Qr_2) / (self.Vr2 * self.rhou_R2 * self.Cp_2)
        statedot[34] = (self.Qcwin2 * (self.Tcwin_2 - self.Tcw_2) / self.Vcr2) + (self.K2 * self.A_2 * (self.Tr_2 - self.Tcw_2) / (self.rhoucw * self.Cpcw * self.Vcr2))

        # 处理更新状态和参数

        return statedot
    #修改m的值
    def Flowout(self,state,bulk2_u, Fout):
        # 出口物料流量
        # 更新状态
        self.state_load(state)
        self.flowIn(bulk2_u, Fout)
        self.params(self.kp2, self.ktr2, self.kd2, self.ktM2)
        self.get_m()
        CM_2out  = self.CM_2  * self.eta2  # 出料单体浓度
        CH2_2out = self.CH2_2 * self.eta2  # 出料氢气浓度
        CC_2out  = self.CC_2  * self.miu2  # 出料催化剂浓度
        CCO_2out = self.CCO_2 * self.miu2  # 出料助催化剂浓度
        P20_1out = self.P20_1 * self.eta2  # 空活性位点浓度
        P20_2out = self.P20_2 * self.eta2  # 空活性位点浓度
        P20_3out = self.P20_3 * self.eta2  # 空活性位点浓度
        P20_4out = self.P20_4 * self.eta2  # 空活性位点浓度

        a10_2out = self.a10_2 * self.eta2  # 位点1活性链0阶矩
        a11_2out = self.a11_2 * self.eta2  # 位点1活性链1阶矩
        a12_2out = self.a12_2 * self.eta2  # 位点1活性链2阶矩
        d10_2out = self.d10_2 * self.eta2  # 位点1死链0阶矩
        d11_2out = self.d11_2 * self.eta2  # 位点1死链1阶矩
        d12_2out = self.d12_2 * self.eta2  # 位点1死链2阶矩

        a20_2out = self.a20_2 * self.eta2  # 位点2活性链0阶矩
        a21_2out = self.a21_2 * self.eta2  # 位点2活性链1阶矩
        a22_2out = self.a22_2 * self.eta2  # 位点2活性链2阶矩
        d20_2out = self.d20_2 * self.eta2  # 位点2死链0阶矩
        d21_2out = self.d21_2 * self.eta2  # 位点2死链1阶矩
        d22_2out = self.d22_2 * self.eta2  # 位点2死链2阶矩

        a30_2out = self.a30_2 * self.eta2  # 位点3活性链0阶矩
        a31_2out = self.a31_2 * self.eta2  # 位点3活性链1阶矩
        a32_2out = self.a32_2 * self.eta2  # 位点3活性链2阶矩
        d30_2out = self.d30_2 * self.eta2  # 位点3死链0阶矩
        d31_2out = self.d31_2 * self.eta2  # 位点3死链1阶矩
        d32_2out = self.d32_2 * self.eta2  # 位点3死链2阶矩

        a40_2out = self.a40_2 * self.eta2  # 位点4活性链0阶矩
        a41_2out = self.a41_2 * self.eta2  # 位点4活性链1阶矩
        a42_2out = self.a42_2 * self.eta2  # 位点4活性链2阶矩
        d40_2out = self.d40_2 * self.eta2  # 位点4死链0阶矩
        d41_2out = self.d41_2 * self.eta2  # 位点4死链1阶矩
        d42_2out = self.d42_2 * self.eta2  # 位点4死链2阶矩
        Fout2_out= self.Fout2
        Qout2_out = self.V_out2
        omiga_out2 = self.omiga_PR2 * self.Df2

        Mn_1 = self.Mp * (self.a11_2 + self.d11_2) / (self.a10_2 + self.d10_2)
        Mn_2 = self.Mp * (self.a21_2 + self.d21_2) / (self.a20_2 + self.d20_2)
        Mn_3 = self.Mp * (self.a31_2 + self.d31_2) / (self.a30_2 + self.d30_2)
        Mn_4 = self.Mp * (self.a41_2 + self.d41_2) / (self.a40_2 + self.d40_2)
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
        result[8] = self.Tr_2
        result[9] = self.PR2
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
        Rp2_1 = self.kp1_21*self.CM_2*self.P20_1+self.kp1_21 * self.CM_2 *  self.a10_2;
        Rp2_2 = self.kp1_22*self.CM_2*self.P20_2+self.kp1_22 * self.CM_2 * self.a20_2;
        Rp2_3 = self.kp1_23*self.CM_2*self.P20_3+self.kp1_23 * self.CM_2 * self.a30_2;
        Rp2_4 = self.kp1_24*self.CM_2*self.P20_4+self.kp1_24 * self.CM_2 * self.a40_2;
        self.m1 = Rp2_1 / self.Rp_2
        self.m2 = Rp2_2 / self.Rp_2
        self.m3 = Rp2_3 / self.Rp_2
        self.m4 = Rp2_4 / self.Rp_2
    def get_plot_result(self,result):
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
        plt.title('反应器2温度')
        plt.xlabel('Time/h')
        plt.ylabel('T/C')
        plt.ylim(50, 80)
        plt.tight_layout()
        plt.show()
        plt.figure(2)
        plt.plot(time, PR)
        plt.title('反应器2产量')
        plt.xlabel('Time/h')
        plt.ylabel('PR/kg')
        plt.ylim(15000, 18000)
        plt.tight_layout()
        plt.show()
        plt.figure(3)
        plt.plot(time, omiga_out)
        plt.title('反应器2固含率')
        plt.ylim(0.3, 0.7)
        plt.xlabel('Time/h')
        plt.ylabel('固含率')
        plt.tight_layout()
        plt.show()
        plt.figure(4)
        plt.plot(time, Mn)
        plt.title('反应器2数均分子量')
        plt.xlabel('Time/h')
        plt.ylabel('数均分子量')
        plt.ylim(3.5e4, 4e4)
        plt.tight_layout()
        plt.show()
        plt.figure(5)
        plt.plot(time, Mw)
        plt.title('反应器2重均分子量')
        plt.xlabel('Time/h')
        plt.ylabel('重均分子量')
        plt.ylim(180000, 260000)
        plt.tight_layout()
        plt.show()
        plt.figure(6)
        plt.plot(time, PDI)
        plt.title('反应器2分散性指数')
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
        plt.title('反应器2分子量分布')
        plt.show()

        return Mn, Mw, PR, W, W_1, W_2 ,W_3 ,W_4
