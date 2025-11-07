from mynetwork import MyNetwork
from myapp import MyApp
import tkinter as tk

if __name__ == '__main__':
    root = tk.Tk()
    app = MyApp(root)
    root.mainloop()

    # network = MyNetwork()
    # network.load_params("params.pkl")