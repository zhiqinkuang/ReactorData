import numpy as np
from math import log, log10
from numpy import logspace
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt



class Reactor1():
    def __init__(self, Df1, Mp, MH2, Vcr1, A_1, rhou_p, rhouc, rhoucw, E, Ed, rhouM1, rhouM2, rhouM3, K1, R, deltaHR,
                 Ti, Tcwin_1, Tin_1, Cpp, Cpcw, a, b, c, Vr1, MC, MCO, KaA, KaM, bulk1_u, init_state, kp1, ktr1, kd1,
                 ktM1):
        self.Df1 = Df1
        self.Mp = Mp
        self.MH2 = MH2
        self.MC = MC
        self.MCO = MCO
        self.Vr1 = Vr1
        self.Vcr1 = Vcr1
        self.A_1 = A_1
        self.E = E
        self.Ed = Ed
        self.rhou_p = rhou_p
        self.rhouc = rhouc
        self.rhoucw = rhoucw
        self.K1 = K1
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
        self.Tin_1 = Tin_1
        self.Tcwin_1 = Tcwin_1
        self.KaM = KaM
        self.KaA = KaA
        self.rhouin = -self.rhouM1 + self.rhouM2 * (self.Tin_1 + 273.13) - self.rhouM3 * (self.Tin_1 + 273.13) ** 2
        self.flowIn(bulk1_u)
        self.state_load(init_state)
        self.kp1= kp1
        self.ktr1 = ktr1
        self.kd1 = kd1
        self.ktM1= ktM1
        self.params(kp1, ktr1, kd1, ktM1)
        self.m1 = 0.1185
        self.m2 = 0.3301
        self.m3 = 0.3702
        self.m4 = 0.1812
        self.r = np.logspace(0, 6, 714)
        self.MW = self.Mp * self.r

    # 加载状态
    def state_load(self, state):
        self.CM_1 = state[0]
        self.CH2_1 = state[1]
        self.CC_1 = state[2]
        self.CCO_1 = state[3]
        self.P10_1 = state[4]
        self.P10_2 = state[5]
        self.P10_3 = state[6]
        self.P10_4 = state[7]
        self.a10_1 = state[8]
        self.a11_1 = state[9]
        self.a12_1 = state[10]
        self.d10_1 = state[11]
        self.d11_1 = state[12]
        self.d12_1 = state[13]
        self.a20_1 = state[14]
        self.a21_1 = state[15]
        self.a22_1 = state[16]
        self.d20_1 = state[17]
        self.d21_1 = state[18]
        self.d22_1 = state[19]
        self.a30_1 = state[20]
        self.a31_1 = state[21]
        self.a32_1 = state[22]
        self.d30_1 = state[23]
        self.d31_1 = state[24]
        self.d32_1 = state[25]
        self.a40_1 = state[26]
        self.a41_1 = state[27]
        self.a42_1 = state[28]
        self.d40_1 = state[29]
        self.d41_1 = state[30]
        self.d42_1 = state[31]
        self.VM_1 = state[32]
        self.Tr_1 = state[33]
        self.Tcw_1 = state[34]

    # 设置输入数据
    def flowIn(self, bulk1_u):
        # 单体流率
        self.FM1 = bulk1_u[0]
        # 氢气流率
        self.FH2_1 = bulk1_u[1]
        # 催化剂流率
        self.FC1 = bulk1_u[2]
        # 助催化剂流率
        self.FCO1 = bulk1_u[3]
        # 冷却水流率
        self.Fcwin1 = bulk1_u[4]
        self.Fin1 = self.FM1 + self.FH2_1 + self.FC1 + self.FCO1

    # 设置动力学参数输入是一个3个4维输入,也是要估计的值
    def params(self, kp1, ktr1, kd1, ktM1):
        kp11 = kp1[0]
        kp12 = kp1[1]
        kp13 = kp1[2]
        kp14 = kp1[3]
        ktr11 = ktr1[0]
        ktr12 = ktr1[1]
        ktr13 = ktr1[2]
        ktr14 = ktr1[3]
        kd11 = kd1[0]
        kd12 = kd1[1]
        kd13 = kd1[2]
        kd14 = kd1[3]
        self.ktM11 = ktM1[0]
        self.ktM12 = ktM1[1]
        self.ktM13 = ktM1[2]
        self.ktM14 = ktM1[3]
        # 反应器1四个位点kp
        self.kp1_11 = kp11 * np.exp(-self.E / (self.R * (self.Tr_1 + 237.13)))
        self.kp1_12 = kp12 * np.exp(-self.E / (self.R * (self.Tr_1 + 237.13)))
        self.kp1_13 = kp13 * np.exp(-self.E / (self.R * (self.Tr_1 + 237.13)))
        self.kp1_14 = kp14 * np.exp(-self.E / (self.R * (self.Tr_1 + 237.13)))
        # 反应器1四个位点的ktr
        self.ktr1_11 = ktr11 * np.exp(-self.E / (self.R * (self.Tr_1 + 237.13)))
        self.ktr1_12 = ktr12 * np.exp(-self.E / (self.R * (self.Tr_1 + 237.13)))
        self.ktr1_13 = ktr13 * np.exp(-self.E / (self.R * (self.Tr_1 + 237.13)))
        self.ktr1_14 = ktr14 * np.exp(-self.E / (self.R * (self.Tr_1 + 237.13)))
        # 反应器1四个位点的kd
        self.kd1_11 = kd11 * np.exp(-self.Ed / (self.R * (self.Tr_1 + 237.13)))
        self.kd1_12 = kd12 * np.exp(-self.Ed / (self.R * (self.Tr_1 + 237.13)))
        self.kd1_13 = kd13 * np.exp(-self.Ed / (self.R * (self.Tr_1 + 237.13)))
        self.kd1_14 = kd14 * np.exp(-self.Ed / (self.R * (self.Tr_1 + 237.13)))

        # 聚合速率
        self.Rp_1 = self.kp1_11 * self.CM_1 * self.P10_1 + self.kp1_12 * self.CM_1 * self.P10_2 + self.kp1_13 * self.CM_1 * self.P10_3 + self.kp1_14 * self.CM_1 * self.P10_4 + self.kp1_11 * self.CM_1 * self.a10_1 + self.kp1_12 * self.CM_1 * self.a20_1 + self.kp1_13 * self.CM_1 * self.a30_1 + self.kp1_14 * self.CM_1 * self.a40_1
        self.omiga_PR1 = self.Rp_1 * self.Mp * self.Vr1 / self.Fin1  # 固含量omiga

        # 链转移速率
        self.Rtr_1 = -(self.ktr1_11 * self.a10_1) * self.CH2_1 ** 0.5 - (
                self.ktr1_12 * self.a20_1) * self.CH2_1 ** 0.5 - (self.ktr1_13 * self.a30_1) * self.CH2_1 ** 0.5 - (
                             self.ktr1_14 * self.a40_1) * self.CH2_1 ** 0.5
        self.KT11 = self.ktr1_11 * self.CH2_1 ** 0.5 + self.ktM11 * self.CM_1
        self.KT12 = self.ktr1_12 * self.CH2_1 ** 0.5 + self.ktM12 * self.CM_1
        self.KT13 = self.ktr1_13 * self.CH2_1 ** 0.5 + self.ktM13 * self.CM_1
        self.KT14 = self.ktr1_14 * self.CH2_1 ** 0.5 + self.ktM14 * self.CM_1

        # 链失活速率
        self.Rd1_1 = -self.kd1_11 * self.P10_1
        self.Rd1_2 = -self.kd1_12 * self.P10_2
        self.Rd1_3 = -self.kd1_13 * self.P10_3
        self.Rd1_4 = -self.kd1_14 * self.P10_4

        # 预聚反应器液相丙烯密度 rhouM
        self.rhouM_1 = -self.rhouM1 + self.rhouM2 * (self.Tr_1 + 273.13) - self.rhouM3 * (self.Tr_1 + 273.13) ** 2

        # 反应器内物料密度
        self.rhou_R1 = self.rhouM_1 * self.rhou_p / (self.rhou_p * (1 - self.omiga_PR1) + self.rhouM_1 * self.omiga_PR1)

        # 流出反应器物料密度
        self.rhou_out1 = (self.rhouM_1 * self.rhou_p) / (
                self.rhou_p * (1 - self.Df1 * self.omiga_PR1) + self.rhouM_1 * self.Df1 * self.omiga_PR1)

        # 出料液相组分和反应器内组分浓度比
        self.eta1 = (self.rhou_out1 / self.rhou_R1) * ((1 - self.Df1 * self.omiga_PR1) / (1 - self.omiga_PR1))
        # 出料固相组分和反应器内固相组分浓度比
        self.miu1 = (self.rhou_out1 / self.rhou_R1) * self.Df1

        # 聚合反应热
        self.Qr_1 = (-self.deltaHR) * self.Rp_1 * self.Vr1

        # 与反应器冷却水的热交换量
        self.Qc_1 = self.K1 * self.A_1 * (self.Tr_1 - self.Tcw_1)

        # 丙烯进料比热容
        self.Cpin1 = self.a + self.b * (self.Tin_1 + 273.13) + self.c * (self.Tin_1 + 273.13) ** 2

        # 混合物料比热容
        self.Cp_1 = (1 - self.omiga_PR1) * (self.a + self.b * (self.Tr_1 + 273.13) + self.c * (
                self.Tr_1 + 273.13) ** 2) + self.Cpp * self.omiga_PR1
        # 出口流率
        self.Fout1 = (self.Fin1 * (((self.rhouM_1 - self.rhou_p) / self.rhouM_1) * (1 - self.omiga_PR1) - 1) - (
                self.rhouM_1 - self.rhou_p) * self.Rp_1 * self.Mp * self.VM_1 * (
                              1 / self.rhouM_1 - 1 / self.rhou_p)) / (
                             (self.rhouM_1 - self.rhou_p) / self.rhouM_1 * (1 - self.Df1 * self.omiga_PR1) - 1)
        # 冷却水流量
        self.Qcwin1 = self.Fcwin1 / self.rhoucw
        # 出口流量
        self.V_out1 = self.Fout1 / self.rhou_out1
        self.PR1 = self.Rp_1 * self.Mp * self.Vr1
    def get_m(self):
        Rp1_1 = self.kp1_11*self.CM_1*self.P10_1+self.kp1_11 * self.CM_1* self.a10_1;
        Rp1_2 = self.kp1_12*self.CM_1*self.P10_2+self.kp1_12 * self.CM_1 * self.a20_1;
        Rp1_3 = self.kp1_13*self.CM_1*self.P10_3+self.kp1_13 * self.CM_1 * self.a30_1;
        Rp1_4 = self.kp1_14*self.CM_1*self.P10_4+self.kp1_14 * self.CM_1 * self.a40_1;
        self.m1 = Rp1_1 / self.Rp_1
        self.m2 = Rp1_2 / self.Rp_1
        self.m3 = Rp1_3 / self.Rp_1
        self.m4 = Rp1_4 / self.Rp_1
    # 状态迭代
    def step(self,state,bulk1_u):
        self.state_load(state)
        self.flowIn(bulk1_u)
        self.params(self.kp1, self.ktr1, self.kd1, self.ktM1)

        statedot = np.zeros((35,))
        # 反应器1的状态变化
        statedot[0] = (self.FM1 / self.Mp - self.eta1 * self.V_out1 * self.CM_1 - self.Vr1 * self.Rp_1) / self.Vr1
        statedot[1] = (self.FH2_1 / self.MH2 - self.eta1 * self.V_out1 * self.CH2_1 - self.Vr1 * (
            -self.Rtr_1)) / self.Vr1
        statedot[2] = (self.FC1 * self.Ti / self.MC - self.miu1 * self.V_out1 * self.CC_1) / self.Vr1
        statedot[3] = (self.FCO1 / self.MCO - self.miu1 * self.V_out1 * self.CCO_1) / self.Vr1

        statedot[4] = (
                self.KaA / 4 * self.CC_1 * self.CCO_1 + self.KaM / 4 * self.CC_1 * self.CM_1 - self.kp1_11 * self.P10_1 * self.CM_1 + self.KT11 * self.a10_1 - self.eta1 * self.V_out1 * self.P10_1 / self.Vr1 - (-self.Rd1_1))
        statedot[5] = (
                self.KaA / 4 * self.CC_1 * self.CCO_1 + self.KaM / 4 * self.CC_1 * self.CM_1 - self.kp1_12 * self.P10_2 * self.CM_1 + self.KT12 * self.a20_1 - self.eta1 * self.V_out1 * self.P10_2 / self.Vr1 - (-self.Rd1_2))
        statedot[6] = (
                self.KaA / 4 * self.CC_1 * self.CCO_1 + self.KaM / 4 * self.CC_1 * self.CM_1 - self.kp1_13 * self.P10_3 * self.CM_1 + self.KT13 * self.a30_1 - self.eta1 * self.V_out1 * self.P10_3 / self.Vr1 - (-self.Rd1_3))
        statedot[7] = (
                self.KaA / 4 * self.CC_1 * self.CCO_1 + self.KaM / 4 * self.CC_1 * self.CM_1 - self.kp1_14 * self.P10_4 * self.CM_1 + self.KT14 * self.a40_1 - self.eta1 * self.V_out1 * self.P10_4 / self.Vr1 - (-self.Rd1_4))
        statedot[8] = self.kp1_11 * self.P10_1 * self.CM_1 - (self.KT11 + self.kd1_11) * self.a10_1 - self.eta1 * self.V_out1 * self.a10_1 / self.Vr1  # 位点1活0
        statedot[9] = self.kp1_11 * self.P10_1 * self.CM_1 - (self.KT11 + self.kd1_11) * self.a11_1 + self.kp1_11 * self.CM_1 * self.a10_1 - self.eta1 * self.V_out1 * self.a11_1 / self.Vr1  # 位点1活1
        statedot[10] = self.kp1_11 * self.P10_1 * self.CM_1 - (self.KT11 + self.kd1_11) * self.a12_1 + self.kp1_11 * self.CM_1 * (2 * self.a11_1 + self.a10_1) - self.eta1 * self.V_out1 * self.a12_1 / self.Vr1  # 位点1活2
        statedot[11] = (self.KT11 + self.kd1_11) * self.a10_1 - self.eta1 * self.V_out1 * self.d10_1 / self.Vr1
        statedot[12] = (self.KT11 + self.kd1_11) * self.a11_1 - self.eta1 * self.V_out1 * self.d11_1 / self.Vr1
        statedot[13] = (self.KT11 + self.kd1_11) * self.a12_1 - self.eta1 * self.V_out1 * self.d12_1 / self.Vr1
        statedot[14] = self.kp1_12 * self.P10_2 * self.CM_1 - (self.KT12 + self.kd1_12) * self.a20_1 - self.eta1 * self.V_out1 * self.a20_1 / self.Vr1  # a20
        statedot[15] = self.kp1_12 * self.P10_2 * self.CM_1 - (self.KT12 + self.kd1_12) * self.a21_1 + self.kp1_12 * self.CM_1 * self.a20_1 - self.eta1 * self.V_out1 * self.a21_1 / self.Vr1  # a21
        statedot[16] = self.kp1_12 * self.P10_2 * self.CM_1 - (self.KT12 + self.kd1_12) * self.a22_1 + self.kp1_12 * self.CM_1 * (2 * self.a21_1 + self.a20_1) - self.eta1 * self.V_out1 * self.a22_1 / self.Vr1  # a22
        statedot[17] = (self.KT12 + self.kd1_12) * self.a20_1 - self.eta1 * self.V_out1 * self.d20_1 / self.Vr1
        statedot[18] = (self.KT12 + self.kd1_12) * self.a21_1 - self.eta1 * self.V_out1 * self.d21_1 / self.Vr1
        statedot[19] = (self.KT12 + self.kd1_12) * self.a22_1 - self.eta1 * self.V_out1 * self.d22_1 / self.Vr1
        statedot[20] = self.kp1_13 * self.P10_3 * self.CM_1 - (self.KT13 + self.kd1_13) * self.a30_1 - self.eta1 * self.V_out1 * self.a30_1 / self.Vr1  # a30
        statedot[21] = self.kp1_13 * self.P10_3 * self.CM_1 - (self.KT13 + self.kd1_13) * self.a31_1 + self.kp1_13 * self.CM_1 * self.a30_1 - self.eta1 * self.V_out1 * self.a31_1 / self.Vr1  # a31
        statedot[22] = self.kp1_13 * self.P10_3 * self.CM_1 - (self.KT13 + self.kd1_13) * self.a32_1 + self.kp1_13 * self.CM_1 * (2 * self.a31_1 + self.a30_1) - self.eta1 * self.V_out1 * self.a32_1 / self.Vr1  # a32
        statedot[23] = (self.KT13 + self.kd1_13) * self.a30_1 - self.eta1 * self.V_out1 * self.d30_1 / self.Vr1
        statedot[24] = (self.KT13 + self.kd1_13) * self.a31_1 - self.eta1 * self.V_out1 * self.d31_1 / self.Vr1
        statedot[25] = (self.KT13 + self.kd1_13) * self.a32_1 - self.eta1 * self.V_out1 * self.d32_1 / self.Vr1
        statedot[26] = self.kp1_14 * self.P10_4 * self.CM_1 - (self.KT14 + self.kd1_14) * self.a40_1 - self.eta1 * self.V_out1 * self.a40_1 / self.Vr1  # a40
        statedot[27] = self.kp1_14 * self.P10_4 * self.CM_1 - (self.KT14 + self.kd1_14) * self.a41_1 + self.kp1_14 * self.CM_1 * self.a40_1 - self.eta1 * self.V_out1 * self.a41_1 / self.Vr1  # a41
        statedot[28] = self.kp1_14 * self.P10_4 * self.CM_1 - (self.KT14 + self.kd1_14) * self.a42_1 + self.kp1_14 * self.CM_1 * (2 * self.a41_1 + self.a40_1) - self.eta1 * self.V_out1 * self.a42_1 / self.Vr1  # a42
        statedot[29] = (self.KT14 + self.kd1_14) * self.a40_1 - self.eta1 * self.V_out1 * self.d40_1 / self.Vr1
        statedot[30] = (self.KT14 + self.kd1_14) * self.a41_1 - self.eta1 * self.V_out1 * self.d41_1 / self.Vr1
        statedot[31] = (self.KT14 + self.kd1_14) * self.a42_1 - self.eta1 * self.V_out1 * self.d42_1 / self.Vr1
        statedot[32] = (self.Fin1 * (1 - self.omiga_PR1) / self.rhouM_1) - ((self.Fin1 * (1 - self.Df1 * self.omiga_PR1) / self.rhouM_1)) - self.Rp_1 * self.Mp * self.VM_1 * (1 / self.rhouM_1 - 1 / self.rhou_p)
        statedot[33] = (self.Fin1 * (self.Cpin1 * self.Tin_1 - self.Cp_1 * self.Tr_1) - self.Qc_1 + self.Qr_1) / (self.Vr1 * self.rhou_R1 * self.Cp_1)
        statedot[34] = (self.Qcwin1 * (self.Tcwin_1 - self.Tcw_1) / self.Vcr1) + (self.K1 * self.A_1 * (self.Tr_1 - self.Tcw_1) / (self.rhoucw * self.Cpcw * self.Vcr1))

        # 处理更新状态和参数


        return statedot

    def Flowout(self,state,bulk1_u):
        self.state_load(state)
        self.flowIn(bulk1_u)
        self.params(self.kp1, self.ktr1, self.kd1, self.ktM1)
        self.get_m()

        # 出口物料流量
        CM_1out = self.CM_1 * self.eta1  # 出料单体浓度
        CH2_1out = self.CH2_1 * self.eta1  # 出料氢气浓度
        CC_1out = self.CC_1 * self.miu1  # 出料催化剂浓度
        CCO_1out = self.CCO_1 * self.miu1  # 出料助催化剂浓度

        P10_1out = self.P10_1 * self.eta1  # 空活性位点浓度
        P10_2out = self.P10_2 * self.eta1  # 空活性位点浓度
        P10_3out = self.P10_3 * self.eta1  # 空活性位点浓度
        P10_4out = self.P10_4 * self.eta1  # 空活性位点浓度

        a10_1out = self.a10_1 * self.eta1
        a11_1out = self.a11_1 * self.eta1
        a12_1out = self.a12_1 * self.eta1
        d10_1out = self.d10_1 * self.eta1
        d11_1out = self.d11_1 * self.eta1
        d12_1out = self.d12_1 * self.eta1
        a20_1out = self.a20_1 * self.eta1
        a21_1out = self.a21_1 * self.eta1
        a22_1out = self.a22_1 * self.eta1
        d20_1out = self.d20_1 * self.eta1
        d21_1out = self.d21_1 * self.eta1
        d22_1out = self.d22_1 * self.eta1
        a30_1out = self.a30_1 * self.eta1
        a31_1out = self.a31_1 * self.eta1
        a32_1out = self.a32_1 * self.eta1
        d30_1out = self.d30_1 * self.eta1
        d31_1out = self.d31_1 * self.eta1
        d32_1out = self.d32_1 * self.eta1
        a40_1out = self.a40_1 * self.eta1
        a41_1out = self.a41_1 * self.eta1
        a42_1out = self.a42_1 * self.eta1
        d40_1out = self.d40_1 * self.eta1
        d41_1out = self.d41_1 * self.eta1
        d42_1out = self.d42_1 * self.eta1
        Fout1_out = self.Fout1
        Vout1_out = self.V_out1
        omiga_out = self.omiga_PR1 * self.Df1  # 出口固含量
        Mn_1 = self.Mp * (self.a11_1 + self.d11_1) / (self.a10_1 + self.d10_1)
        Mn_2 = self.Mp * (self.a21_1 + self.d21_1) / (self.a20_1 + self.d20_1)
        Mn_3 = self.Mp * (self.a31_1 + self.d31_1) / (self.a30_1 + self.d30_1)
        Mn_4 = self.Mp * (self.a41_1 + self.d41_1) / (self.a40_1 + self.d40_1)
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
        result[8] = self.Tr_1
        result[9] = self.PR1
        result[10] = omiga_out

        # 输出状态
        Fout = np.zeros((35,))
        Fout[0] = CM_1out
        Fout[1] = CH2_1out
        Fout[2] = CC_1out
        Fout[3] = CCO_1out
        Fout[4] = P10_1out
        Fout[5] = P10_2out
        Fout[6] = P10_3out
        Fout[7] = P10_4out
        Fout[8] = a10_1out
        Fout[9] = a11_1out
        Fout[10] = a12_1out
        Fout[11] = d10_1out
        Fout[12] = d11_1out
        Fout[13] = d12_1out
        Fout[14] = a20_1out
        Fout[15] = a21_1out
        Fout[16] = a22_1out
        Fout[17] = d20_1out
        Fout[18] = d21_1out
        Fout[19] = d22_1out
        Fout[20] = a30_1out
        Fout[21] = a31_1out
        Fout[22] = a32_1out
        Fout[23] = d30_1out
        Fout[24] = d31_1out
        Fout[25] = d32_1out
        Fout[26] = a40_1out
        Fout[27] = a41_1out
        Fout[28] = a42_1out
        Fout[29] = d40_1out
        Fout[30] = d41_1out
        Fout[31] = d42_1out
        Fout[32] = Fout1_out
        Fout[33] = Vout1_out
        Fout[34] = omiga_out

        return Fout, result
    # 显示结果
    def plot_result(self,time,result):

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
        plt.title('温度')
        plt.xlabel('Time/h')
        plt.ylabel('T/C')
        plt.ylim(50, 80)
        plt.tight_layout()
        plt.show()
        plt.figure(2)
        plt.plot(time, PR)
        plt.title('产量')
        plt.xlabel('Time/h')
        plt.ylabel('PR/kg')
        plt.ylim(8000, 8600)
        plt.tight_layout()
        plt.show()
        plt.figure(3)
        plt.plot(time, omiga_out)
        plt.title('固含率')
        plt.ylim(0.3, 0.7)
        plt.xlabel('Time/h')
        plt.ylabel('固含率')
        plt.tight_layout()
        plt.show()
        plt.figure(4)
        plt.plot(time, Mn)
        plt.title('数均分子量')
        plt.xlabel('Time/h')
        plt.ylabel('数均分子量')
        plt.ylim(3.6e4, 4e4)
        plt.tight_layout()
        plt.show()
        plt.figure(5)
        plt.plot(time, Mw)
        plt.title('重均分子量')
        plt.xlabel('Time/h')
        plt.ylabel('重均分子量')
        plt.ylim(230000, 2360000)
        plt.tight_layout()
        plt.show()
        plt.figure(6)
        plt.plot(time, PDI)
        plt.title('分散性指数')
        plt.xlabel('Time/h')
        plt.ylabel('分散性指数')
        plt.ylim(5, 8)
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
        plt.title('分子量分布')
        plt.show()

        return Mn, Mw, PR, W, W_1, W_2, W_3, W_4

