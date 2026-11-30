"""
案例：
    演示自动微分模块，循环实现 计算梯度，更新参数

需求：
1.定义点w = 10 requires_grad=True dtype=torch.float32
2.定义函数loss = x**2 + 20
3.利用梯度下降法循环迭代1000求最优解
3.1正向计算（前向传播）
3.2梯度清零w.grad.zero_O
3.3反向传播
3.4梯度更新w.data = w.data - 0.01 * w.grad

"""
#导包
import torch

#1.定义点w = 10 requires_grad=True dtype=torch.float32
#参1：初始值 参2：是否自动微分(求导) 参3：数据类型,浮点型
w = torch.tensor(10.0, requires_grad=True, dtype=torch.float32)

#2.定义函数loss = x**2 + 20
loss =w**2 + 20 #求导：loss' = 2*w

#3.利用梯度下降法循环迭代1000求最优解
print(f'开始 权重初始值 w = {w} ,(0.01 *w.grad):无, loss:{loss}')

#3.1正向计算（前向传播）
for i in range(1,101):   #循环100次
    loss = w**2 + 20     #正向计算

#3.2梯度清零w.grad.zero_O
    if w.grad is not None:
         w.grad.zero_()
#3.3反向传播
    loss.sum().backward()
#3.4梯度更新w.data = w.data - 0.01 * w.grad
    #print(f'梯度值为: {w.grad}')
    w.data = w.data - 0.01 * w.grad
#打印结果
    print(f'第{i}次 权重初始值 w = {w} ,{0.01 *w.grad:.5f}, loss:{loss:.5f}')

#4.打印最终结果.
print(f'权重：{w},梯度：{w.grad},损失：{loss}')

