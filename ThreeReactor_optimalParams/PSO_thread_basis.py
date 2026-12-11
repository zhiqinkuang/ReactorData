import numpy as np
import random
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

def pso(N, Max_iteration, lb, ub, dim, fobj):
    # PSO Parameters
    Vmax = 6
    wMax = 0.1
    wMin = 0.1
    c1 = 2
    c2 = 2

    # Initialization
    pos = np.zeros((N, dim))
    vel = np.zeros((N, dim))
    pBestScore = np.full(N, np.inf)
    pBest = np.zeros((N, dim))
    gBest = np.zeros(dim)
    gBestScore = np.inf
    cg_curve = np.zeros(Max_iteration)

    # Initializing positions and velocities
    for i in range(N):
        for j in range(dim):
            pos[i, j] = (ub[j] - lb[j]) * np.random.rand() + lb[j]
            vel[i, j] = 0.3 * np.random.rand()

    def evaluate_particle(i):
        # Evaluate fitness
        fitness = fobj(pos[i, :])
        return i, fitness

    # Main PSO loop
    for l in range(Max_iteration):
        # Check boundaries
        for i in range(N):
            Flag4ub = pos[i, :] > ub
            Flag4lb = pos[i, :] < lb
            pos[i, :] = pos[i, :] * (~(Flag4ub + Flag4lb)) + ub * Flag4ub + lb * Flag4lb

        # Parallel fitness evaluation
        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(evaluate_particle, i) for i in range(N)]
            for future in futures:
                i, fitness = future.result()

                if pBestScore[i] > fitness:
                    pBestScore[i] = fitness
                    pBest[i, :] = pos[i, :]

                if gBestScore > fitness:
                    gBestScore = fitness
                    gBest = pos[i, :]

        # Update inertia weight
        w = wMax - l * ((wMax - wMin) / Max_iteration)

        # Update velocity and position
        for i in range(N):
            for j in range(dim):
                vel[i, j] = w * vel[i, j] + c1 * np.random.rand() * (
                            pBest[i, j] - pos[i, j]) + c2 * np.random.rand() * (gBest[j] - pos[i, j])

                if vel[i, j] > Vmax:
                    vel[i, j] = Vmax
                elif vel[i, j] < -Vmax:
                    vel[i, j] = -Vmax

                pos[i, j] += vel[i, j]

        cg_curve[l] = gBestScore

    return gBestScore, gBest, cg_curve


# Example usage:
def rastrigin_function(x):
    return 10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

def rosenbrock_function(x):
    return sum(100.0 * (x[1:] - x[:-1]**2.0)**2.0 + (1 - x[:-1])**2.0)

N = 50  # Number of particles
Max_iteration = 500  # Maximum number of iterations
# lb = np.array([-5.12, -5.12])
# ub = np.array([5.12, 5.12])
# dim = 2

lb = np.array([-5, -5])
ub = np.array([5, 5])
dim = 2

gBestScore, gBest, cg_curve = pso(N, Max_iteration, lb, ub, dim, rosenbrock_function)

print("Global Best Score (Rosenbrock):", gBestScore)
print("Global Best Position (Rosenbrock):", gBest)

plt.plot(cg_curve)
plt.xlabel('Iteration')
plt.ylabel('Best Fitness')
plt.title('Convergence Curve (Rosenbrock)')
plt.show()
