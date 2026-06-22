import numpy as np
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
import scipy.linalg as la
import scipy
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
torch.set_default_dtype(torch.float64)
import time
np.random.seed(0)
torch.manual_seed(0)

class ANN(nn.Module):
    def __init__(self, hinder_size):
        super().__init__()
        self.linear1 = nn.Linear(2, hinder_size)  # 全连接层
        self.Tanh = nn.Tanh()
        self.Relu = nn.ReLU()

    def Sin(self, x):
        return torch.sin(1 * x)

    def forward(self, x):
        x = self.Sin(self.linear1(x))
        return x

class ANN1(nn.Module):
    def __init__(self, hinder_size):
        super().__init__()
        self.linear1 = nn.Linear(2, hinder_size)  # 全连接层
        self.Tanh = nn.Tanh()
        self.Relu = nn.ReLU()
        self.linear2 = nn.Linear(hinder_size, 1)

    def Sin(self, x):
        return torch.sin(1 * x)

    def forward(self, x):
        x = self.Sin(self.linear1(x))
        x = self.linear2(x)
        return x

class ANN_c(nn.Module):
    def __init__(self, hinder_size):
        super().__init__()
        self.linear1 = nn.Linear(2, hinder_size)  # 全连接层
        self.Tanh = nn.Tanh()
        self.Relu = nn.ReLU()

    def Cos(self, x):
        return torch.cos(1 * x)

    def forward(self, x):
        x = self.Cos(self.linear1(x))
        return x

# 均匀生成点
# '''''''''                    '''''

def get_points(N):
    # genrate point in the domain
    point = torch.rand(N, 2)
    return point

def get_bound_points(N):

    # genrate point in the domain
    N = int(np.around(N / 3))
    index1 = torch.linspace(0, 1, N).reshape(N, 1)
    xb3 = torch.cat((index1, torch.full_like(index1, 0)), dim=1)
    xb4 = torch.cat((torch.ones_like(index1) * 1, index1), dim=1)
    xb5 = torch.cat((torch.full_like(index1, 0), index1), dim=1)
    point = torch.cat((xb3, xb4, xb5), dim=0)
    return point

def get_bound_points1(N):

    # genrate point in the domain
    N = int(np.around(N / 1))
    index1 = torch.linspace(0, 1, N).reshape(N, 1)
    xb3 = torch.cat((index1, torch.full_like(index1, 0)), dim=1)
    return xb3

def fun(X, scale1, scale2):

    # u = torch.sin(torch.pi * xrx) * torch.cos(10 * torch.pi * xry) + torch.sin(2 * torch.pi * xrx) * torch.cos(20 * torch.pi * xry)
    xrx, xry = torch.chunk(X, 2, 1)
    u_xx = - torch.pi ** 2 * torch.sin(torch.pi * xrx * scale1) * torch.cos(torch.pi * xry * scale2) * scale1 * scale1 - 4 * torch.pi ** 2 * torch.sin(2 * torch.pi * xrx * scale1) * torch.cos(2 * torch.pi * xry * scale2) * scale1 * scale1
    u_yy = - torch.pi ** 2 * torch.sin(torch.pi * xrx * scale1) * torch.cos(torch.pi * xry * scale2) * scale2 * scale2 - 4 * torch.pi ** 2 * torch.sin(2 * torch.pi * xrx * scale1) * torch.cos(2 * torch.pi * xry * scale2) * scale2 * scale2

    y3 = u_yy - 100 * u_xx
    return y3

def fun_b(X, scale1, scale2):

    xrx, xry = torch.chunk(X, 2, 1)
    y = torch.sin(torch.pi * xrx * scale1) * torch.cos(torch.pi * xry * scale2) + torch.sin(2 * torch.pi * xrx * scale1) * torch.cos(2 * torch.pi * xry * scale2)
    return y

def weights_init_co(rang):
    def weights_init11(module):
        if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
            torch.nn.init.uniform_(module.weight, a=-rang, b=rang)
            torch.nn.init.uniform_(module.bias, a=-rang, b=rang)
    return weights_init11

def net_multiscale(numb, numb_ib1, numb_ib2, numb_neu, gamma1, gamma2, net_wight):
    np.random.seed(0)
    torch.manual_seed(0)
    # 修改的参数
    scale1 = 1
    scale2 = 10

    inner = get_points(numb)
    bound = get_bound_points(numb_ib1)
    bound1 = get_bound_points1(numb_ib2)

    net3 = ANN(numb_neu)
    net3.apply(weights_init_co(net_wight))
    net4 = ANN1(numb_neu)
    net5 = ANN_c(numb_neu)
    net5.linear1.weight = net3.linear1.weight
    net5.linear1.bias = net3.linear1.bias

    start = time.time()
    t = net3(inner)
    wei = net3.linear1.weight
    a = - wei[:, 0] ** 2
    a = a.reshape(1, numb_neu)
    t_xx = t * a
    a = - wei[:, 1] ** 2
    a = a.reshape(1, numb_neu)
    t_yy = t * a

    f_t1 = t_yy - 100 * t_xx
    f_g1 = fun(inner, scale1, scale2)

    # bound
    f_t2 = net3(bound)
    f_g2 = fun_b(bound, scale1, scale2)

    a = wei[:, 1]
    a = a.reshape(1, numb_neu)
    f_t3 = a * net5(bound1)
    f_g3 = fun_b(bound1, scale1, scale2) * 0

    A = torch.cat([f_t1, f_t2 * gamma1, f_t3 * gamma2], dim=0)
    L = torch.cat([f_g1, f_g2 * gamma1, f_g3 * gamma2], dim=0)

    # 求伪逆  H beta = T   -> beta = H'T  matmul:多维矩阵相乘  (未使用正则化)
    A = A.detach().numpy()
    X, r, rank, s = scipy.linalg.lstsq(A, L)
    # print("running time ", time.time() - start)
    X1 = torch.tensor(X[0: numb_neu], dtype=torch.float64)
    X1 = torch.unsqueeze(X1, 0)

    # 组装成神经网络
    net4.linear1.weight = net3.linear1.weight
    net4.linear1.bias = net3.linear1.bias
    net4.linear2.weight = Parameter(X1.reshape(1, numb_neu))
    net4.linear2.bias = Parameter(torch.tensor([0.0]))

    diam = 100
    x1 = torch.linspace(0, 1, diam)
    X, Y = torch.meshgrid(x1, x1)
    Z = torch.cat((X.flatten()[:, None], Y.flatten()[:, None]), dim=1)

    predw = net4(Z)
    dataw = torch.sin(torch.pi * Z[:, 0] * scale1) * torch.cos(torch.pi * Z[:, 1] * scale2) + torch.sin(2 * torch.pi * Z[:, 0] * scale1) * torch.cos(2 * torch.pi * Z[:, 1] * scale2)
    dataw = dataw.reshape(dataw.shape[0], 1)
    error_loss = torch.norm(dataw - predw, p=2) / torch.norm(dataw, p=2)
    # error_mse = torch.mean((dataw - predw) ** 2)

    return error_loss.item()

def net_multiscale_net(numb, numb_ib1, numb_ib2, numb_neu, gamma1, gamma2, net_wight):
    np.random.seed(0)
    torch.manual_seed(0)
    # 修改的参数
    scale1 = 1
    scale2 = 10

    inner = get_points(numb)
    bound = get_bound_points(numb_ib1)
    bound1 = get_bound_points1(numb_ib2)

    net3 = ANN(numb_neu)
    net3.apply(weights_init_co(net_wight))
    net4 = ANN1(numb_neu)
    net5 = ANN_c(numb_neu)
    net5.linear1.weight = net3.linear1.weight
    net5.linear1.bias = net3.linear1.bias

    start = time.time()
    t = net3(inner)
    wei = net3.linear1.weight
    a = - wei[:, 0] ** 2
    a = a.reshape(1, numb_neu)
    t_xx = t * a
    a = - wei[:, 1] ** 2
    a = a.reshape(1, numb_neu)
    t_yy = t * a

    f_t1 = t_yy - 100 * t_xx
    f_g1 = fun(inner, scale1, scale2)

    # bound
    f_t2 = net3(bound)
    f_g2 = fun_b(bound, scale1, scale2)

    a = wei[:, 1]
    a = a.reshape(1, numb_neu)
    f_t3 = a * net5(bound1)
    f_g3 = fun_b(bound1, scale1, scale2) * 0

    A = torch.cat([f_t1, f_t2 * gamma1, f_t3 * gamma2], dim=0)
    L = torch.cat([f_g1, f_g2 * gamma1, f_g3 * gamma2], dim=0)

    # 求伪逆  H beta = T   -> beta = H'T  matmul:多维矩阵相乘  (未使用正则化)
    A = A.detach().numpy()
    X, r, rank, s = scipy.linalg.lstsq(A, L)
    # print("running time ", time.time() - start)
    X1 = torch.tensor(X[0: numb_neu], dtype=torch.float64)
    X1 = torch.unsqueeze(X1, 0)

    # 组装成神经网络
    net4.linear1.weight = net3.linear1.weight
    net4.linear1.bias = net3.linear1.bias
    net4.linear2.weight = Parameter(X1.reshape(1, numb_neu))
    net4.linear2.bias = Parameter(torch.tensor([0.0]))

    diam = 100
    x1 = torch.linspace(0, 1, diam)
    X, Y = torch.meshgrid(x1, x1)
    Z = torch.cat((X.flatten()[:, None], Y.flatten()[:, None]), dim=1)

    predw = net4(Z)
    dataw = torch.sin(torch.pi * Z[:, 0] * scale1) * torch.cos(torch.pi * Z[:, 1] * scale2) + torch.sin(2 * torch.pi * Z[:, 0] * scale1) * torch.cos(2 * torch.pi * Z[:, 1] * scale2)
    dataw = dataw.reshape(dataw.shape[0], 1)
    error_loss = torch.norm(dataw - predw, p=2) / torch.norm(dataw, p=2)

    return error_loss.item(), net4

numb = 2666
numb_ib1 = 1966
numb_ib2 = 1930
numb_neu = 2000
gamma1 = 4317.580439848330000000
gamma2 = 5351.422245118520000000
net_wight = 53.762341586269400000

error = net_multiscale(numb, numb_ib1, numb_ib2, numb_neu, gamma1, gamma2, net_wight)
print(error)