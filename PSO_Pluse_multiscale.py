import random
import numpy as np
from MultiScale import net_multiscale
from MultiScale import net_multiscale_net
import torch
import os
import sys
import time
# np.random.seed(int(time.time() * 1000) % 1000000)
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
            [random.uniform(- 0.2 * (bound[1] - bound[0]), 0.2 * (bound[1] - bound[0])) for bound in bounds])
        self.mutation_bound = np.array(
            [0.1 * (bound[1] - bound[0]) for bound in bounds])
        self.best_position = np.copy(self.position)
        self.best_value = float('inf')

    def update_velocity(self, iter, max_iter, elite_position, global_best_position):
        w_max = 0.9
        w_min = 0.4
        c1_max = 2.5
        c1_min = 0.5
        c2_max = 2.5
        c2_min = 0.5
        c3 = 0.4

        r1, r2, r3 = random.random(), random.random(), random.random()
        cognitive_velocity = (c1_max - (iter / max_iter) / (c1_max - c1_min)) * r1 * (self.best_position - self.position)
        social_velocity = (c2_min + (iter / max_iter) / (c2_max - c2_min)) * r2 * (global_best_position - self.position)
        elite_velocity = c3 * r3 * (elite_position - self.position)
        self.velocity = (w_max - (iter / max_iter) / (w_max - w_min)) * self.velocity + cognitive_velocity + social_velocity + elite_velocity
        self.mutation_bound = self.mutation_bound * np.exp(- iter / max_iter)
        self.mutation = np.random.normal(loc=0.0, scale=self.mutation_bound, size=None)

    def update_position(self, bounds, mutation_rate=0.1):
        if random.random() < mutation_rate:
            self.position += self.velocity + self.mutation
        else:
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
    for iter in range(max_iter):
        min1_value = float('inf')
        min2_value = float('inf')
        min1_particle = None
        min2_particle = None
        for particle in particles:
            value = objective(particle.position)
            if value < particle.best_value:
                particle.best_value = value
                particle.best_position = np.copy(particle.position)
            if value < global_best_value:
                global_best_value = value
                global_best_position = np.copy(particle.position)
            if value < min1_value:
                # 如果比最小值还小，更新次小值为原最小值，并更新最小值
                min2_value = min1_value
                min2_particle = min1_particle
                min1_value = value
                min1_particle = particle
            elif value < min2_value:
                # 如果介于最小值和次小值之间，更新次小值
                min2_value = value
                min2_particle = particle

        # 计算精英引导位置（例如取两个最优粒子的平均值）
        if min1_particle and min2_particle:
            elite_position = (min1_particle.position + min2_particle.position) / 2
        else:
            elite_position = global_best_position  # 退化为全局最优

        for particle in particles:
            particle.update_velocity(iter, max_iter, elite_position, global_best_position)
            particle.update_position(bounds)

        save_ite = np.concatenate((np.array([global_best_value]).reshape(1, 1), global_best_position.reshape(1, 7)), axis=1)
        save = np.vstack((save, save_ite))
        print("iter； ", iter, "Best Value: %10.8e" % global_best_value)

    return global_best_position, global_best_value, save

# 定义搜索空间
num_particles = 10
max_iter = 100
# inner, bound, nueral, gamma, net_weight
bounds = [(10, 3000), (10, 3000), (10, 3000), (1, 2000), (0.0001, 10000), (0.0001, 10000), (0.0001, 100)]

# 执行粒子群优化
best_position, best_value, save = particle_swarm_optimization(objective_function, bounds, num_particles, max_iter)
np.savetxt('savePluse.csv', save, delimiter=',')
print(f"Best Position: {best_position}")
print(f"Best Value: {best_value}")

best_value, net = objective_function_net(best_position)
print("best_value: ", best_value)
torch.save(net.state_dict(), 'model_mul_plus_sin.mdl')