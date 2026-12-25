from MLP.InputLayer.InputLayer import InputLayer
from resources.DataSet import DataSet as TrainSet

data = TrainSet()  # Đã có data.x_tr, data.y_tr, data.x_val, data.y_val

input_layer = InputLayer(n_features=784)

for X_batch, y_batch in create_mini_batches(data.x_tr, data.y_tr, batch_size=64, shuffle=True):
    A0 = input_layer.forward(X_batch)  # A0 có shape (64, 784), dtype float32
    # Từ đây truyền A0 vào lớp ẩn thứ nhất...
    break