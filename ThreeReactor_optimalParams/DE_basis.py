import numpy as np
import matplotlib.pyplot as plt


def rastrigin_function(x):
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))

def rosenbrock_function(x):
    return sum(100.0 * (x[1:] - x[:-1]**2.0)**2.0 + (1 - x[:-1])**2.0)

def de(N, Max_iteration, lb, ub, dim, fobj, F=0.5, CR=0.9):
    # DE Parameters
    pop = np.random.rand(N, dim) * (ub - lb) + lb
    pop_score = np.array([fobj(ind) for ind in pop])
    best_idx = np.argmin(pop_score)
    gBest = pop[best_idx]
    gBestScore = pop_score[best_idx]
    cg_curve = np.zeros(Max_iteration)

    for l in range(Max_iteration):
        for i in range(N):
            # Mutation
            idxs = [idx for idx in range(N) if idx != i]
            a, b, c = pop[np.random.choice(idxs, 3, replace=False)]
            mutant = np.clip(a + F * (b - c), lb, ub)

            # Crossover
            cross_points = np.random.rand(dim) < CR
            if not np.any(cross_points):
                cross_points[np.random.randint(0, dim)] = True
            trial = np.where(cross_points, mutant, pop[i])

            # Selection
            f_trial = fobj(trial)
            if f_trial < pop_score[i]:
                pop[i] = trial
                pop_score[i] = f_trial
                if f_trial < gBestScore:
                    gBest = trial
                    gBestScore = f_trial

        cg_curve[l] = gBestScore

    return gBestScore, gBest, cg_curve


# Example usage:
N = 50  # Number of individuals
Max_iteration = 500  # Maximum number of iterations
lb = np.array([-5, -5])
ub = np.array([5, 5])
dim = 2

gBestScore, gBest, cg_curve = de(N, Max_iteration, lb, ub, dim, rosenbrock_function)

print("Global Best Score (DE, Rastrigin):", gBestScore)
print("Global Best Position (DE, Rastrigin):", gBest)

plt.plot(cg_curve)
plt.xlabel('Iteration')
plt.ylabel('Best Fitness')
plt.title('Convergence Curve (DE, Rastrigin)')
plt.show()
