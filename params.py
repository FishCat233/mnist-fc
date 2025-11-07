import pickle as pkl
import numpy as np


def load_params(path="params.pkl"):
    with open(path, "rb") as f:
        params = pkl.load(f)
        return params


def save_params(params, path="params.pkl"):
    with open(path, "wb") as f:
        pkl.dump(params, f)


def init_params():
    # 初始化参数
    params = {}
    params['W1'] = np.random.randn(784, 50) * (np.sqrt(2/784))
    params['B1'] = np.zeros(50, )
    params['W2'] = np.random.randn(50, 50) * (np.sqrt(2/50))
    params['B2'] = np.zeros(50, )
    params['W3'] = np.random.randn(50, 10) * (np.sqrt(2/50))
    params['B3'] = np.zeros(10)
    save_params(params)


if __name__ == "__main__":
    init_params()
