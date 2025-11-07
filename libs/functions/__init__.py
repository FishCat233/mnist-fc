import numpy as np


def cross_entropy_error(y, t):
    # batch 版本的交叉熵损失函数
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)

    batch_size = y.shape[0]
    loss = -np.sum(t * np.log(y + 1e-8)) / batch_size
    return loss




def softmax(x):
    # 多样本版本的softmax
    if x.ndim == 2:
        x -= np.max(x, axis=1, keepdims=True)   # 减去最大值，增加数值稳定性（防溢出）

        # 计算分母
        exp_x = np.exp(x)
        row_sums = np.sum(exp_x, axis=1, keepdims=True)

        # 计算结果
        res = exp_x / row_sums
        return res

    x = x - np.max(x) # 防溢出
    return np.exp(x) / np.sum(np.exp(x))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))