from copyreg import pickle

import numpy as np
from sympy import numer

from mynetwork import MyNetwork
from PIL import Image, ImageOps
import sys

network = MyNetwork()
network.load_params("nova.pkl")


def normalize(arr):
    """
    正则化numpy数组，使其值在0到1之间。

    参数：
        arr (numpy.ndarray): 需要正则化的numpy数组。

    返回：
        numpy.ndarray: 正则化后的数组。
    """
    min_val = np.min(arr)
    max_val = np.max(arr)
    normalized_arr = (arr - min_val) / (max_val - min_val)
    return normalized_arr


if __name__ == '__main__':
    img = Image.open("number.png")
    img = img.convert("L")
    img.thumbnail((28, 28))
    # img.show()
    x = np.array(img).flatten()
    x = normalize(x)
    x = np.abs(1 - x)
    network.predict(x, show_plot=True)
