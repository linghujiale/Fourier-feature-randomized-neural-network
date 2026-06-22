import random
import numpy as np
from MultiScale import net_multiscale
from MultiScale import net_multiscale_net
import torch
import os
import sys

# np.random.seed(0)
# random.seed(0)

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
sys.stdout = Logger('GA_Rand.txt')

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

def initialize_population(pop_size, bounds):
    return [[random.uniform(bound[0], bound[1]) for bound in bounds] for _ in range(pop_size)]

# def tournament_selection(population, values, tournament_size=3):
#     selected = []
#     for _ in range(2):
#         candidates_indices = random.sample(range(len(population)), tournament_size)
#         best_idx = min(candidates_indices, key=lambda idx: values[idx])
#         selected.append(population[best_idx])
#     return selected

def roulette_wheel_selection(population, values, num_selected=2):
    # Calculate the total fitness
    values = [1 / x for x in values]
    total_fitness = np.sum(values)

    # Calculate the selection probabilities
    probabilities = values / total_fitness

    # Select individuals based on the roulette wheel method
    selected_indices = np.random.choice(len(population), size=num_selected, p=probabilities)

    # Return the selected individuals
    return [population[idx] for idx in selected_indices]

def crossover(parent1, parent2, crossover_rate):
    if random.random() < crossover_rate:
        point = random.randint(1, len(parent1)-1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
    else:
        child1, child2 = parent1.copy(), parent2.copy()
    return child1, child2

def mutate(child, bounds, mutation_rate):
    return [random.uniform(bounds[i][0], bounds[i][1]) if random.random() < mutation_rate else gene for i, gene in enumerate(child)]

def genetic_algorithm(objective, bounds, pop_size, max_generations, crossover_rate, mutation_rate):
    population = initialize_population(pop_size, bounds)
    best_individual = None
    best_value = float('inf')
    save = np.ones((1, 8))

    for generation in range(max_generations):
        values = [objective(ind) for ind in population]
        current_best_idx = np.argmin(values)
        current_best_val = values[current_best_idx]

        if current_best_val < best_value:
            best_value = current_best_val
            best_individual = population[current_best_idx].copy()

        save_row = np.concatenate(([best_value], best_individual)).reshape(1,8)
        save = np.vstack((save, save_row))
        print(f"Generation: {generation:3d}, Best Value: {best_value:10.8e}")

        new_population = [population[idx].copy() for idx in np.argsort(values)[:2]]

        while len(new_population) < pop_size:
            # parents = tournament_selection(population, values)
            parents = roulette_wheel_selection(population, values)
            child1, child2 = crossover(*parents, crossover_rate)
            new_population.extend([mutate(child1, bounds, mutation_rate), mutate(child2, bounds, mutation_rate)])

        population = new_population[:pop_size]

    return best_individual, best_value, save

# 参数配置
pop_size = 10
max_generations = 100
crossover_rate = 0.8
mutation_rate = 0.1
bounds = [(10, 3000), (10, 3000), (10, 3000), (1, 2000), (0.0001, 10000), (0.0001, 10000), (0.0001, 100)]
# 运行遗传算法
best_pos, best_val, save_data = genetic_algorithm(objective_function, bounds, pop_size,
                                                max_generations, crossover_rate, mutation_rate)
np.savetxt('saveGA.csv', save_data, delimiter=',')
print(f"\nOptimization Results:\nBest Position: {best_pos}\nBest Value: {best_val}")

best_value, net = objective_function_net(best_pos)
print("best_value: ", best_value)
torch.save(net.state_dict(), 'model_mul_ga_sin.mdl')

