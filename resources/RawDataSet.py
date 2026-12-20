import numpy as np
import tensorflow as tf


class RawDataSet:
    def __init__(self):
        # 1. Tải dữ liệu gốc từ TensorFlow
        (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = tf.keras.datasets.mnist.load_data()

        # 2. Chuẩn hóa [0, 1] và duỗi 28x28 -> 784
        x_train = (x_train_raw.astype(np.float32) / 255.0).reshape(-1, 784)
        x_test = (x_test_raw.astype(np.float32) / 255.0).reshape(-1, 784)

        # 3. Ánh xạ nhãn 0..9 -> 0..9 cho lớp đầu ra 10 nơ-ron
        y_train = y_train_raw
        y_test = y_test_raw

        self.x_train = x_train
        self.x_test = x_test
        self.y_train = y_train
        self.y_test = y_test