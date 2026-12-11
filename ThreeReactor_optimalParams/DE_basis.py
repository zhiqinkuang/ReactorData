import numpy as np
from scipy.stats import cauchy
import matplotlib.pyplot as plt


class SHADE:
    def __init__(self, obj_func, dim, pop_size=100, max_gen=1000):
        self.obj_func = obj_func
        self.dim = dim
        self.pop_size = pop_size
        self.max_gen = max_gen
        self.H = 100  # History size
        self.M_cr = np.full(self.H, 0.5)
        self.M_f = np.full(self.H, 0.5)
        self.pop = np.random.rand(self.pop_size, self.dim) * 10 - 5  # Initialize in range [-5, 5]
        self.fitness = np.apply_along_axis(self.obj_func, 1, self.pop)
        self.archive = []
        self.best_fitness_history = []

    def evolve(self):
        gen = 0
        while gen < self.max_gen:
            new_pop = np.zeros_like(self.pop)
            for i in range(self.pop_size):
                idxs = [idx for idx in range(self.pop_size) if idx != i]
                x = self.pop[i]
                r1, r2, r3 = self.pop[np.random.choice(idxs, 3, replace=False)]
                jrand = np.random.randint(self.dim)

                cr = np.clip(np.random.normal(self.M_cr[gen % self.H], 0.1), 0, 1)
                f = np.clip(cauchy.rvs(self.M_f[gen % self.H], 0.1), 0, 1)

                v = x + f * (r1 - r2 + r3 - x)
                u = np.where(np.random.rand(self.dim) < cr, v, x)
                u[jrand] = v[jrand]

                new_fitness = self.obj_func(u)
                if new_fitness < self.fitness[i]:
                    new_pop[i] = u
                    self.archive.append(self.pop[i])
                    self.M_cr[gen % self.H] = cr
                    self.M_f[gen % self.H] = f
                else:
                    new_pop[i] = self.pop[i]

            self.pop = new_pop
            self.fitness = np.apply_along_axis(self.obj_func, 1, self.pop)

            # 记录每代的最佳适应度
            best_fitness = np.min(self.fitness)
            self.best_fitness_history.append(best_fitness)

            gen += 1

        best_idx = np.argmin(self.fitness)
        return self.pop[best_idx], self.fitness[best_idx]


# 目标函数示例：Rastrigin 函数
def rastrigin(x):
    return 10 * len(x) + sum(xi ** 2 - 10 * np.cos(2 * np.pi * xi) for xi in x)


# 使用 SHADE 优化 2 维 Rastrigin 函数
shade = SHADE(obj_func=rastrigin, dim=2, pop_size=100, max_gen=1000)
best_solution, best_fitness = shade.evolve()

print("最佳解决方案：", best_solution)
print("最佳适应度：", best_fitness)

# 绘制收敛曲线
plt.figure(figsize=(10, 6))
plt.plot(shade.best_fitness_history, label='Best Fitness')
plt.xlabel('Generation')
plt.ylabel('Fitness')
plt.title('Convergence Curve')
plt.legend()
plt.grid(True)
plt.show()
