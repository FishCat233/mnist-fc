import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import lineStyles
from torchgen.executorch.api.et_cpp import return_names

from libs.functions import *
from libs.layer import Affine, SoftmaxWithLoss, ReLU
from mnist import load_mnist
from params import load_params, save_params

# 加载训练集
(X_train, t_train), (X_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=True)

# 加载参数
params = load_params()

# 加载模型
A1 = Affine(params['W1'], params['B1'])
relu1 = ReLU()
A2 = Affine(params['W2'], params['B2'])
relu2 = ReLU()
A3 = Affine(params['W3'], params['B3'])
relu3 = ReLU()
softmax_with_loss = SoftmaxWithLoss()


def predict(x):
    # 使用模型进行预测
    x = A1.forward(x)
    x = relu1.forward(x)
    x = A2.forward(x)
    x = relu2.forward(x)
    x = A3.forward(x)
    x = relu3.forward(x)
    return x


def predict_with_t(x, t):
    # 使用模型进行预测，并返回损失值
    x = A1.forward(x)
    x = relu1.forward(x)
    x = A2.forward(x)
    x = relu2.forward(x)
    x = A3.forward(x)
    x = relu3.forward(x)
    x = softmax_with_loss.forward(x, t)
    return x


def accuracy(x, t):
    y = predict(x)
    y = np.argmax(y, axis=1)
    t = np.argmax(t, axis=1)
    accuracy = np.sum(y == t) / float(x.shape[0])
    return accuracy


if __name__ == '__main__':
    # 一些用于显示图像的参数
    # plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文乱码

    train_acc_list = []
    test_acc_list = []

    # TODO: SGD随机梯度下降来实现训练，并保存结果
    # 训练超参数
    learning_rate = 0.05
    iters_num = 60000
    batch_size = 100
    save_param = True
    save_param_per_epoch = True

    train_size = X_train.shape[0]
    iter_per_epoch = max(train_size / batch_size, 1)
    for i in range(iters_num):
        # mini-batch 抽样
        batch_mask = np.random.choice(train_size, batch_size)
        x_batch = X_train[batch_mask]
        t_batch = t_train[batch_mask]

        # 计算梯度
        loss_batch = predict_with_t(x_batch, t_batch)
        grad = softmax_with_loss.backward()
        grad = relu3.backward(grad)
        grad = A3.backward(grad)
        grad = relu2.backward(grad)
        grad = A2.backward(grad)
        grad = relu1.backward(grad)
        grad = A1.backward(grad)

        # 更新参数
        A1.w -= learning_rate * A1.dw
        A1.b -= learning_rate * A1.db
        A2.w -= learning_rate * A2.dw
        A2.b -= learning_rate * A2.db
        A3.w -= learning_rate * A3.dw
        A3.b -= learning_rate * A3.db

        # 记录过程
        if i % iter_per_epoch == 0:
            train_acc = accuracy(X_train, t_train)
            test_acc = accuracy(X_test, t_test)
            train_acc_list.append(train_acc)
            test_acc_list.append(test_acc)
            print(f"epoch {int(i / iter_per_epoch)} | train acc: {train_acc} | test acc: {test_acc} | last loss: {loss_batch}")

            if save_param_per_epoch:
                # 保存当前epoch的参数
                params["W1"] = A1.w
                params["B1"] = A1.b
                params["W2"] = A2.w
                params["B2"] = A2.b
                params["W3"] = A3.w
                params["B3"] = A3.b
                save_params(params, f"./params/{int(i/iter_per_epoch)}_tr{train_acc:.4f}_tt{test_acc:.4f}.pkl")


    if save_param:
        params["W1"] = A1.w
        params["B1"] = A1.b
        params["W2"] = A2.w
        params["B2"] = A2.b
        params["W3"] = A3.w
        params["B3"] = A3.b
        save_params(params)

    plt.title("Losing in Train!")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.0)
    x = np.arange(len(train_acc_list))
    plt.plot(x, train_acc_list, label="train acc", linestyle='--')
    plt.plot(x, test_acc_list, label="test acc")
    plt.legend(loc="lower right")
    plt.show()
