import io
import tkinter as tk
import numpy as np
import win32gui

from mynetwork import MyNetwork
from PIL import Image, ImageGrab

class MyApp:
    def __init__(self, root):
        self.root = root
        self.network = None
        self.root.title("手写板")
        self.canvas = tk.Canvas(root, width=280, height=280, bg='white')
        # self.canvas.pack()
        self.canvas.place(x=0,y=0)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drawing)
        self.button_clear = tk.Button(root, text="清除", command=self.clear)
        self.button_clear.pack()
        self.button_predict = tk.Button(root, text="识别", command=self.predict)
        self.button_predict.pack()
        # self.image = Image.new("RGB", (280, 280), "white")
        self.drawing = False

    def draw(self, event):
        if self.drawing:
            self.canvas.create_oval(event.x, event.y, event.x, event.y, width=5, fill="black")
            # self.image.putpixel((event.x, event.y), (0, 0, 0))

    def start_drawing(self, event):
        self.drawing = True

    def stop_drawing(self, event):
        self.drawing = False

    def clear(self):
        self.canvas.delete("all")
        # self.image = Image.new("RGB", (300, 300), "white")

    def predict(self):
        if self.network is None:
            self.network = MyNetwork()
            self.network.load_params("99_tr0.9653_tt0.9455.pkl")

        # 读取画板
        # 莫名其妙有bug的方法一
        # rx = self.root.winfo_x()
        # ry = self.root.winfo_y()
        # c1 = self.canvas.winfo_x()
        # c2 = self.canvas.winfo_y()
        # print(rx, ry, c1, c2)
        #
        # x = self.root.winfo_rootx() + self.canvas.winfo_x()   # TODO: 莫名奇妙的坐标偏移
        # y = self.root.winfo_rooty() + self.canvas.winfo_y()
        # x1 = x + self.canvas.winfo_width()
        # y1 = y + self.canvas.winfo_height()
        # img = ImageGrab.grab()

        HWND = win32gui.GetFocus()
        rect = win32gui.GetWindowRect(HWND)
        x = rect[0]
        y = rect[1]
        x1 = x + self.canvas.winfo_width()
        y1 = y + self.canvas.winfo_height()
        img = ImageGrab.grab((x,y,x1,y1))
        # img.thumbnail((28,28))
        # img = img.convert('L')
        img.show()
        # x = np.array(img).flatten()