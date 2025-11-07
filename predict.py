import matplotlib.pyplot as plt
import numpy as np
import random
from libs.layer import Affine, SoftmaxWithLoss, ReLU
from mnist import load_mnist
from params import load_params

# 加载训练集
(X_train, t_train), (X_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=True)

# 加载参数
params = load_params("99_tr0.9653_tt0.9455.pkl")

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


if __name__ == '__main__':
    no = random.randint(0,10000)
    img = X_test[no]
    res = predict(img)
    img = img.reshape(28, 28)
    plt.figure("预测结果")
    plt.axis('on')
    plt.xlabel(f"Label: {np.argmax(t_test[no])}\nPredict: {np.argmax(res)}")
    plt.imshow(img)
    plt.show()
    pass