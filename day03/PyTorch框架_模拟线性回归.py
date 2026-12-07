#导入相关模块
import torch
from torch.utils.data import TensorDataset       #构造数据集对象
from torch.utils.data import DataLoader          #数据加载器
from torch import nn                             #nn模块中有平方损失函数和假设函数
from torch import optim                          #optim模块中有优化器函数
from sklearn.datasets import make_regression     #创建线性回归模型数据集
import matplotlib.pyplot as plt                  #可视化

plt.rcParams['font.sans-serif']=['simHei'] #用来正常显示中文标签
plt.rcParams['axes.unicode_minus']=False #用来正常显示负号

#1.定义函数，用来创建线性回归模型数据集
def create_dataset():
    #1.1 创建数据集对象
    x,y,coef =make_regression(
        n_samples = 100,    #样本数
        n_features = 1,     #特征数
        noise =10,          #噪声
        coef = True,        #返回真实的系数,默认为False,返回值为None
        random_state=3,     #随机种子，随机种子相同，输出数据相同
        bias = 14.5         #偏置项，默认为0
    )
    #1.2 将numpy数组转换为tensor张量
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    #1.3 返回结果
    return x,y,coef

#2.定义函数，表示模型训练
def train(x,y,coef):
    pass


#3.测试
if __name__ == '__main__':
    #3.1 创建数据集
    x, y, coef = create_dataset()
    #print(f'x: {x}, y: {y}, coef: {coef}')

    #3.2 模型训练
    train(x,y,coef)