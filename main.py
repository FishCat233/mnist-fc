import tkinter as tk

from myapp import MyApp

if __name__ == '__main__':
    root = tk.Tk()
    app = MyApp(root)
    root.mainloop()

    # network = MyNetwork()
    # network.load_params("params.pkl")