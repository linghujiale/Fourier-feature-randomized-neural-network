import random
import numpy as np
from MultiScale import net_multiscale
from MultiScale import net_multiscale_net
import torch
import os
import sys

class Logger(object):
    def __init__(self, filename="Default.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass

path = os.path.abspath(os.path.dirname(__file__))
type = sys.getfilesystemencoding()
sys.stdout = Logger('Rand.txt')
# 粒子群算法参数
class Particle:
    def __init__(self, bounds):
        self.position = np.array([random.uniform(bound[0], bound[1]) for bound in bounds])
        self.velocity = np.array(
            [random.uniform(- 0.1 * (bound[1] - bound[0]), 0.1 * (bound[1] - bound[0])) for bound in bounds])
        self.best_position = np.copy(self.position)
        self.best_value = float('inf')

    def update_velocity(self, global_best_position, w=0.7, c1=2, c2=2):
        r1, r2 = random.random(), random.random()
        cognitive_velocity = c1 * r1 * (self.best_position - self.position)
        social_velocity = c2 * r2 * (global_best_position - self.position)
        self.velocity = w * self.velocity + cognitive_velocity + social_velocity

    # def update_position(self, bounds, mutation_rate=0.1, sigma=5):
    #     if np.random.rand() < mutation_rate:
    #         noise = np.random.normal(0, sigma, len(self.position))
    #         self.position += self.velocity + noise
    #     else:
    #         self.position += self.velocity
    #     # 确保粒子不会超出边界
    #     self.position = np.clip(self.position, [bound[0] for bound in bounds], [bound[1] for bound in bounds])

    def update_position(self, bounds):
        self.position += self.velocity
        # 确保粒子不会超出边界
        self.position = np.clip(self.position, [bound[0] for bound in bounds], [bound[1] for bound in bounds])


def objective_function(x):
    # 示例目标函数：Rosenbrock函数
    numb_i = int(np.around(x[0]))
    numb_ib1 = int(np.around(x[1]))
    numb_ib2 = int(np.around(x[2]))
    numb_neu = int(np.around(x[3]))
    gamma1 = x[4]
    gamma2 = x[5]
    net_wight = x[6]
    return net_multiscale(numb_i, numb_ib1, numb_ib2, numb_neu, gamma1, gamma2, net_wight)

def objective_function_net(x):
    # 示例目标函数：Rosenbrock函数
    numb_i = int(np.around(x[0]))
    numb_ib1 = int(np.around(x[1]))
    numb_ib2 = int(np.around(x[2]))
    numb_neu = int(np.around(x[3]))
    gamma1 = x[4]
    gamma2 = x[5]
    net_wight = x[6]
    return net_multiscale_net(numb_i, numb_ib1, numb_ib2, numb_neu, gamma1, gamma2, net_wight)

# 粒子群优化算法
def particle_swarm_optimization(objective, bounds, num_particles, max_iter):
    particles = [Particle(bounds) for _ in range(num_particles)]
    global_best_value = float('inf')
    global_best_position = None

    save = np.ones([1, 8])
    for _ in range(max_iter):
        for particle in particles:
            value = objective(particle.position)
            if value < particle.best_value:
                particle.best_value = value
                particle.best_position = np.copy(particle.position)
            if value < global_best_value:
                global_best_value = value
                global_best_position = np.copy(particle.position)

        for particle in particles:
            particle.update_velocity(global_best_position)
            particle.update_position(bounds)

        save_ite = np.concatenate((np.array([global_best_value]).reshape(1, 1), global_best_position.reshape(1, 7)), axis=1)
        save = np.vstack((save, save_ite))
        print("iter； ", _, "Best Value: %10.8e" % global_best_value)

    return global_best_position, global_best_value, save


# 定义搜索空间
num_particles = 10
max_iter = 100
# inner, bound, nueral, gamma, net_weight
bounds = [(10, 5000), (10, 3000), (10, 3000), (1, 2000), (0.0001, 10000), (0.0001, 10000), (0.0001, 100)]

# 执行粒子群优化
best_position, best_value, save = particle_swarm_optimization(objective_function, bounds, num_particles, max_iter)

np.savetxt('savePso.csv', save, delimiter=',')
print(f"Best Position: {best_position}")
print(f"Best Value: {best_value}")

best_value, net = objective_function_net(best_position)
print("best_value: ", best_value)
torch.save(net.state_dict(), 'model_mul_pso_sin.mdl')
