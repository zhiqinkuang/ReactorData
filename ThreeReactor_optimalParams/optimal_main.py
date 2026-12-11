import  reactor_stable_fit as fit
import  simple_stable_fit as ssf

# 总的优化程序
def main():
    kp21 = 3.2e5
    kp22 = 7.0e5
    kp23 = 8.5e5
    kp24 = 3.5e5

    ktr21 = 1.2E+04
    ktr22 = 7.5E+03
    ktr23 = 3.6E+03
    ktr24 = 8.5E+02
    ktM21 = 1.0e3
    ktM22 = 7.5e2
    ktM23 = 3e2
    ktM24 = 3e1

    kd2 = 0.65
    x=[kp21, kp22, kp23, kp24, ktr21, ktr22, ktr23, ktr24, ktM21, ktM22, ktM23, ktM24, kd2]
    fitvalue = fit.AllReactor().stable_fitness(x)

    print("最后适应度值：", fitvalue)
# lb = np.array([1e5, 4e5, 4.0e5, 1.7e5, 7.0e3, 4.3e3, 1.5e3, 1.3e2, 3.5e2, 3.0e2, 1.5e2, 2.5e1, 0.5])  # 下界
# ub = np.array([5e5, 1e6, 1.4e6, 5.3e5, 2.1e4, 2.2e4, 6.3e3, 1.0e3, 1.5e3, 1.5e3, 1.0e3, 1.5e2, 0.7])  # 上界
# dim = 13  # 维度

if __name__ == '__main__':
    main()