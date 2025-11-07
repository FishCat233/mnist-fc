from libs.functions import *
import matplotlib.pyplot as plt
import numpy as np

iters_num = 1000
batch_size = 100
train_loss_list = np.arange(0, 1, 1/(iters_num*batch_size+1))

plt.title("Losing in Train!")
plt.xlabel("Iter")
plt.ylabel("Loss")
plt.ylim(0, 1.0)
plt.plot(np.arange(0, iters_num * batch_size + 1), train_loss_list)
plt.show()
