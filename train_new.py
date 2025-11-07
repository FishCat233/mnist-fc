from mynetwork import MyNetwork
from test_read_data import network

network = MyNetwork()
network.load_params("params.pkl")

if __name__ == '__main__':
    network.train(save_final_params=True, show_plot=True)
