from mnist import load_mnist
from mynetwork import MyNetwork
import matplotlib.pyplot as plt
import random
import numpy as np

(x_train, t_train), (x_test, t_test) = load_mnist(flatten=True,
                                                  normalize=False,
                                                  one_hot_label=True)

network = MyNetwork()
network.load_params("99_tr0.9653_tt0.9455.pkl")

if __name__ == '__main__':
    no = random.randint(0, 10000)
    img = x_test[no]
    res = network.predict(img)
    img = img.reshape(28, 28)
    plt.figure("预测结果")
    plt.axis('on')
    plt.xlabel(f"Label: {np.argmax(t_test[no])}\nPredict: {np.argmax(res)}")
    plt.imshow(img)
    plt.show()
    pass
