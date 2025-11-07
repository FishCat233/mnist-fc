import collections
import matplotlib.pyplot as plt
import numpy as np
import pickle as pkl

from libs.layer import Affine, ReLU, SoftmaxWithLoss
from mnist import load_mnist


class MyNetwork:
    def __init__(self):
        # 初始化参数
        self.layers = collections.OrderedDict()
        self.layers["A1"] = Affine(np.random.randn(784, 50), np.zeros(50, ))
        self.layers["Relu1"] = ReLU()
        self.layers["A2"] = Affine(np.random.randn(50, 50), np.zeros(50, ))
        self.layers["Relu2"] = ReLU()
        self.layers["A3"] = Affine(np.random.randn(50, 10), np.zeros(10, ))
        self.layers["Relu3"] = ReLU()  # 勿删，训练的时候是有这层的
        self.out_layer = SoftmaxWithLoss()
        self.grad = collections.OrderedDict()

    def load_params(self, path="params.pkl") -> None:
        """
        加载参数
        :param path: 参数文件.pkl路径
        """
        with open(path, "rb") as f:
            params = pkl.load(f)

        for layer_no, layer_name in enumerate(("A1", "A2", "A3")):
            for prefix in ("W", "B"):
                setattr(self.layers[layer_name], f"{prefix.lower()}", params[f"{prefix}{layer_no + 1}"])

    def save_params(self, path="params.pkl") -> None:
        """
        保存参数
        :param path: 保存路径以及文件名
        :return:
        """
        params = {}
        for layer_no, layer_name in enumerate(("A1", "A2", "A3")):
            for prefix in ("W", "B"):
                params[f"{prefix}{layer_no + 1}"] = getattr(self.layers[layer_name], f"{prefix.lower()}")

        with open(path, "wb") as f:
            pkl.dump(params, f)

    def predict(self, x, show_plot=False):
        o = np.copy(x)
        if len(x.shape) == 1:
            x = np.expand_dims(x, axis=0)
        for layer in self.layers.values():
            x = layer.forward(x)

        if show_plot:
            plt.figure("预测结果")
            plt.axis('on')
            plt.xlabel(f"Predict: {np.argmax(x)}")
            plt.imshow(np.reshape(o, (28, 28)))
            plt.show()
        return x

    def _predict_with_t(self, x, t):
        """
        前向传播后计算损失并返回
        """
        for layer in self.layers.values():
            x = layer.forward(x)
        loss = self.out_layer.forward(x, t)
        return x

    def _accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        t = np.argmax(t, axis=1)
        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy

    def _gradient(self):
        """
        计算上次前向传播的梯度
        """
        layers = list(self.layers.values())
        layers.reverse()
        dx = self.out_layer.backward()
        for layer in layers:
            dx = layer.backward(dx)

    def train(self, learning_rate=0.1, iters_num=60000, batch_size=100, save_final_params=True,
              save_params_per_epoch=False, show_plot=False):
        """
        使用 SGD 随机梯度下降法进行学习
        """
        # 加载训练集
        (X_train, t_train), (X_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=True)

        train_acc_list = []
        test_acc_list = []
        train_size = X_train.shape[0]
        iter_per_epoch = max(train_size / batch_size, 1)

        for i in range(iters_num):
            # mini-batch 抽样
            batch_mask = np.random.choice(train_size, batch_size)
            x_batch = X_train[batch_mask]
            t_batch = t_train[batch_mask]

            # 计算梯度
            loss_batch = self._predict_with_t(x_batch, t_batch)
            self._gradient()

            # 更新参数
            for layer_name in ("A1", "A2", "A3"):
                self.layers[layer_name].w -= learning_rate * self.layers[layer_name].dw
                self.layers[layer_name].b -= learning_rate * self.layers[layer_name].db

            # 记录过程
            if i % iter_per_epoch == 0:
                train_acc = self._accuracy(X_train, t_train)
                test_acc = self._accuracy(X_test, t_test)
                train_acc_list.append(train_acc)
                test_acc_list.append(test_acc)
                print(
                    f"epoch {int(i / iter_per_epoch)} | train acc: {train_acc} | test acc: {test_acc}")

                if save_params_per_epoch:
                    # 保存当前epoch的参数
                    self.save_params(f"./params/{int(i / iter_per_epoch)}_tr{train_acc:.4f}_tt{test_acc:.4f}.pkl")

        if save_final_params:
            self.save_params()

        if show_plot:
            plt.title("Losing in Train!")
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy")
            plt.ylim(0, 1.0)
            x = np.arange(len(train_acc_list))
            plt.plot(x, train_acc_list, label="train acc", linestyle='--')
            plt.plot(x, test_acc_list, label="test acc")
            plt.legend(loc="lower right")
            plt.show()
