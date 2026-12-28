from MLP.InputLayer.InputLayer import InputLayer
from resources.DataSet import TrainSet
from MLP.OutputLayer.Output import OutputLayer
import numpy as np

data = TrainSet()
n_features = data.x_tr.shape[1]
n_classes = int(np.max(data.y_tr)) + 1

input_layer = InputLayer(n_features=784)
output_layer = OutputLayer(n_features=784, n_classes=10, l2=1e-4, seed=42)

epochs = 20
print(f"Bắt đầu huấn luyện OutputLayer baseline: {n_features} -> {n_classes} ({epochs} epochs)")
for epoch in range(1, epochs + 1):
    epoch_losses = []
    for X_batch, y_batch in TrainSet.create_mini_batches(
        data.x_tr, data.y_tr, batch_size=64, shuffle=True
    ):
        A0 = input_layer.forward(X_batch)  # (64, 784), float32
        output_layer.forward(A0)
        loss = output_layer.backward_and_update(y_batch, lr=0.1)
        epoch_losses.append(loss)

    A0_val = input_layer.forward(data.x_val)
    val_loss, val_acc = output_layer.evaluate(A0_val, data.y_val)
    if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
        print(f"Epoch {epoch:2d}/{epochs} | val_loss: {val_loss:.4f} | val_acc: {val_acc * 100:.2f}%")

# Vẽ ranh giới giữa 2 lớp đầu ra ngẫu nhiên
A0_val = input_layer.forward(data.x_val)
output_layer.visualize_random_class_boundary(A0_val, data.y_val)