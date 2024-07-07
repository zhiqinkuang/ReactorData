import numpy as np
import random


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

    # Main PSO loop
    for l in range(Max_iteration):
        # Check boundaries
        for i in range(N):
            Flag4ub = pos[i, :] > ub
            Flag4lb = pos[i, :] < lb
            pos[i, :] = pos[i, :] * (~(Flag4ub + Flag4lb)) + ub * Flag4ub + lb * Flag4lb

        for i in range(N):
            # Evaluate fitness
            fitness = fobj(pos[i, :])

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
def objective_function(x):
    return np.sum(x ** 2)  # Example objective function: Sphere function


N = 50  # Number of particles
Max_iteration = 500  # Maximum number of iterations
lb = np.array([-10, -10])  # Lower bounds
ub = np.array([10, 10])  # Upper bounds
dim = 2  # Dimension of the search space

gBestScore, gBest, cg_curve = pso(N, Max_iteration, lb, ub, dim, objective_function)

print("Global Best Score:", gBestScore)
print("Global Best Position:", gBest)

import matplotlib.pyplot as plt

plt.plot(cg_curve)
plt.xlabel('Iteration')
plt.ylabel('Best Fitness')
plt.title('Convergence Curve')
plt.show()
