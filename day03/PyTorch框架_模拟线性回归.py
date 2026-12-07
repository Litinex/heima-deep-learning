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
    #2.1 创建数据集对象. 把tensor ---> 数据集对象 ---> 数据集加载器
    dataset = TensorDataset(x, y)

    #2.2 创建数据加载器对象.
    #参1：数据集对象 参2：批次大小 参三：是否打乱数据（训练集打乱，测试集不打乱）
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    #3.创建初始的 线性回归模型
    #参1：输入特征维度 参二：输出特征维度
    model = nn.Linear(in_features=1, out_features=1)

    #4.创建损失函数对象
    criterion = nn.MSELoss()

    #5.创建优化器对象
    #参1：模型参数 参2：学习率
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    #6.模型训练
    #6.1 定义变量,分别表示：训练轮数，每轮平均损失，训练总损失值，训练样本数
    epochs,loss_list,total_loss,total_sample = 100 ,[],0.0,0
    #6.2 开始训练，按轮训练
    for epoch in range(epochs):      # epoch的值：0 , 1, 2, ... ,99
    #6.3 每轮是分批次训练，所以从数据加载器中获取去批次数据
        for train_x ,train_y in dataloader:  #7批(16 16 16 16 16 16 4)
    #6.4 模型预测
            y_pred = model(train_x)
    #6.5 计算每批平均损失值
            loss = criterion(y_pred, train_y.reshape(-1,1))
    #6.6 记算总损失和样本批次数
            total_loss += loss.item()
            total_sample += 1
    #6.7 梯度清零 + 反向传播 + 梯度更新
            optimizer.zero_grad()
            loss.backward()       #计算梯度
            optimizer.step()      #梯度更新
    #6.8 把本轮的平均损失值添加到列表中
            loss_list.append(total_loss/total_sample)  #把本轮的平均损失值添加到列表中
            print(f'轮数: {epoch+1}, loss: {loss_list[-1]}')  # 打印本轮的平均损失值
    #7.打印最终的训练成果
    print(f'{epoch}轮的平均损失分别为：{loss_list[-1]}')
    print(f'模型参数,权重: {model.weight}, 偏置: {model.bias}')
    #8.绘制损失曲线
    plt.figure(figsize=(8, 4))
    plt.scatter(x.numpy(), y.numpy(), s=12, alpha=0.6, label='样本数据(含噪声)')

    x_line = torch.linspace(x.min(), x.max(), 100).reshape(-1, 1)
    with torch.no_grad():
        y_line = model(x_line)

    plt.plot(x_line.numpy(), y_line.numpy(), 'r-', lw=2, label='模型拟合')
    plt.plot(x_line.numpy(),
             (coef.item() * x_line + 14.5).numpy(),
             'g--', lw=2, label='真实 y = w*x + 14.5')
    plt.legend()
    plt.show()

#3.测试
if __name__ == '__main__':
    #3.1 创建数据集
    x, y, coef = create_dataset()
    #print(f'x: {x}, y: {y}, coef: {coef}')

    #3.2 模型训练
    train(x,y,coef)

