import numpy as np
import random
import matplotlib.pyplot as plt
import reactor_stable_fit as rsf
import simple_stable_fit as ssf
import time
from concurrent.futures import ThreadPoolExecutor

# 该算法用于寻找最优参数
class PSO:
    def __init__(self):
        self.N = 30 # 种群数量
        self.Max_iteration = 100 # 最大迭代次数
        self.lb = np.array([1e5, 4e5, 4.0e5, 1.7e5, 7.0e3, 4.3e3, 1.5e3, 1.3e2, 3.5e2, 3.0e2, 1.5e2, 2.5e1, 0.5])  # 下界
        self.ub = np.array([5e5, 1e6, 1.4e6, 5.3e5, 2.1e4, 2.2e4, 6.3e3, 1.0e3, 1.5e3, 1.5e3, 1.0e3, 1.5e2, 0.7])  # 上界
        self.dim = 13  # 维度
        self.all_reactor = rsf.AllReactor()

    def pso(self, fobj):
        # PSO Parameters
        Vmax = 6
        wMax = 0.1
        wMin = 0.1
        c1 = 2
        c2 = 2

        # Initialization
        pos = np.zeros((self.N, self.dim))
        vel = np.zeros((self.N, self.dim))
        pBestScore = np.full(self.N, np.inf)
        pBest = np.zeros((self.N, self.dim))
        gBest = np.zeros(self.dim)
        gBestScore = np.inf
        cg_curve = np.zeros(self.Max_iteration)

        # Initializing positions and velocities
        for i in range(self.N):
            for j in range(self.dim):
                pos[i, j] = (self.ub[j] - self.lb[j]) * np.random.rand() + self.lb[j]
                vel[i, j] = 0.3 * np.random.rand()

        # Main PSO loop
        for l in range(self.Max_iteration):
            # Check boundaries
            for i in range(self.N):
                Flag4ub = pos[i, :] > self.ub
                Flag4lb = pos[i, :] < self.lb
                pos[i, :] = pos[i, :] * (~(Flag4ub + Flag4lb)) + self.ub * Flag4ub + self.lb * Flag4lb

            # Evaluate fitness using multithreading
            with ThreadPoolExecutor() as executor:
                fitness_values = list(executor.map(fobj, pos))

            for i in range(self.N):
                fitness = fitness_values[i]

                if pBestScore[i] > fitness:
                    pBestScore[i] = fitness
                    pBest[i, :] = pos[i, :]

                if gBestScore > fitness:
                    gBestScore = fitness
                    gBest = pos[i, :]

            # Update inertia weight
            w = wMax - l * ((wMax - wMin) / self.Max_iteration)

            # Update velocity and position
            for i in range(self.N):
                for j in range(self.dim):
                    vel[i, j] = w * vel[i, j] + c1 * np.random.rand() * (
                                pBest[i, j] - pos[i, j]) + c2 * np.random.rand() * (gBest[j] - pos[i, j])

                    if vel[i, j] > Vmax:
                        vel[i, j] = Vmax
                    elif vel[i, j] < -Vmax:
                        vel[i, j] = -Vmax

                    pos[i, j] += vel[i, j]

            cg_curve[l] = gBestScore
            print("当前代数：", l)

        return gBestScore, gBest, cg_curve

    # Example usage:
    def rastrigin_function(self, x):
        return 10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

    def rosenbrock_function(self, x):
        return sum(100.0 * (x[1:] - x[:-1]**2.0)**2.0 + (1 - x[:-1])**2.0)

    def three_reactor_fit(self, x):
        try:
            fitValue = self.all_reactor.stable_fitness(x)
        except Exception as e:
            print("计算出界", e)
            fitValue = 1.1e22
        return fitValue

    def plot_res(self, cg_curve):
        plt.plot(cg_curve)
        plt.xlabel('Iteration')
        plt.ylabel('Best Fitness')
        plt.title('Convergence Curve (Rastrigin)')
        plt.show()

    def main(self):
        gBestScore, gBest, cg_curve = self.pso(self.three_reactor_fit)
        print("Global Best Score (Rastrigin):", gBestScore)
        print("Global Best Position (Rastrigin):", gBest)
        self.plot_res(cg_curve)

if __name__ == '__main__':
    start_time = time.time()

    PSO().main()
    end_time = time.time()

    # 计算运行时间
    elapsed_time = end_time - start_time
    print(f"代码运行时间：{elapsed_time}秒")
