import sys
from pathlib import Path as FilePath
import numpy as np

# Đảm bảo chạy được cả khi gọi trực tiếp lẫn chạy qua `python -m MLP.Supervisor`
ROOT_DIR = FilePath(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from MLP.InputLayer.InputLayer import InputLayer
from MLP.HiddenLayer.ReLU import ReLu
from MLP.HiddenLayer.Dropout import Dropout
from MLP.OutputLayer.Output import OutputLayer
from resources.DataSet import TrainSet


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Tính ma trận nhầm lẫn kích thước (n_classes, n_classes)."""
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_p = np.asarray(y_pred, dtype=np.int64).ravel()
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_t, y_p):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1
    return cm


def print_confusion_matrix(cm: np.ndarray, label_offset: int = 0, top_k_pairs: int = 5):
    """In ma trận nhầm lẫn gọn gàng và liệt kê các cặp dễ nhầm nhất."""
    n_classes = cm.shape[0]
    labels = [str(i + label_offset) for i in range(n_classes)]
    print("\nMa trận nhầm lẫn (hàng: nhãn thật, cột: dự đoán):")
    header = r"True\Pred | " + " ".join(f"{lbl:>4}" for lbl in labels)
    print(header)
    print("-" * len(header))
    for i, row in enumerate(cm):
        print(f"{labels[i]:>9} | " + " ".join(f"{val:4d}" for val in row))

    # Tìm các cặp (i, j) với i != j có số lần nhầm lớn nhất
    mistakes = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                mistakes.append((cm[i, j], labels[i], labels[j]))
    mistakes.sort(reverse=True)

    if mistakes:
        print(f"Top {min(top_k_pairs, len(mistakes))} cặp nhầm lẫn nhiều nhất:")
        for count, t_lbl, p_lbl in mistakes[:top_k_pairs]:
            print(f"  - Thật {t_lbl} -> Dự đoán {p_lbl}: {count} mẫu")


def save_checkpoint(
    path: FilePath,
    hidden_layer: ReLu,
    output_layer: OutputLayer,
    epoch: int,
    val_loss: float,
    val_acc: float,
    history: dict,
):
    """Lưu trọng số tốt nhất của cả ReLu và OutputLayer theo validation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        W1=hidden_layer.W,
        b1=hidden_layer.b,
        W2=output_layer.W,
        b2=output_layer.b,
        epoch=np.array([epoch], dtype=np.int64),
        val_loss=np.array([val_loss], dtype=np.float64),
        val_acc=np.array([val_acc], dtype=np.float64),
        train_loss=np.asarray(history["train_loss"], dtype=np.float64),
        val_loss_hist=np.asarray(history["val_loss"], dtype=np.float64),
        val_acc_hist=np.asarray(history["val_acc"], dtype=np.float64),
    )


def forward_all(X, input_layer, hidden_layers, output_layer, dropouts, training=True):
    """Lan truyền xuôi qua đủ 3 tầng: Input -> Hidden (ReLU) -> Output (Softmax)."""
    A = input_layer.forward(X)
    for i, layer in enumerate(hidden_layers):
        A = layer.forward(A)
        if i < len(dropouts):  # Dropout sau lớp 1, 2, 3
            A = dropouts[i].forward(A, training=training)
    return output_layer.forward(A)

def backward_and_update(y_batch, hidden_layers=[], output_layer=OutputLayer, dropouts=[], lr=0.001, use_adam=True):
    dA = output_layer.backward(y_batch)
    for i in reversed(range(len(hidden_layers))):
        if i < len(dropouts):
            dA = dropouts[i].backward(dA)
        dA = hidden_layers[i].backward(dA)

    output_layer.update(lr=lr)
    for layer in hidden_layers:
        if use_adam:
            layer.update_adam(lr=lr)
        else:
            layer.update(lr=lr)

def main(
    hidden_units: int = 128,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 0.03,
    l2: float = 5e-4+1e-3,
    seed: int = 42,
    label_offset: int = 0,
    visualize_boundary: bool = False,
    checkpoint_path: str = "checkpoints/mlp_relu128_best.npz",
    resume_from_checkpoint: bool = False,
):
    data = TrainSet()

    n_features = int(data.x_tr.shape[1])
    n_classes = 10


    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
    }

    hidden_dim = 200
    dropout_rate = 0.1

    input_layer = InputLayer(n_features=n_features)

    hidden_layers = [
        ReLu(in_features=n_features, out_features=300, l2=1e-4, seed=42),
        ReLu(in_features=300, out_features=100, l2=1e-4, seed=43),
        ReLu(in_features=100, out_features=100, l2=1e-4, seed=44),
        ReLu(in_features=100, out_features=hidden_dim, l2=1e-4, seed=45),
    ]

    dropouts = [
        Dropout(rate=dropout_rate, seed=101),
        Dropout(rate=dropout_rate, seed=102),
        Dropout(rate=dropout_rate, seed=103),
    ]

    # OutputLayer của em nối tiếp từ 200 nơ-ron
    output_layer = OutputLayer(n_features=hidden_dim, n_classes=n_classes, l2=1e-4, seed=46)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    ckpt_file = FilePath(__file__).resolve().parent / checkpoint_path

    # if resume_from_checkpoint and ckpt_file.exists():
    #     ckpt = np.load(ckpt_file)
        # for hidden_layer in hidden_layers:
        #     if "W1" in ckpt and "W2" in ckpt:
        #         hidden_layer.W = ckpt["W1"].astype(np.float32)
        #         hidden_layer.b = ckpt["b1"].astype(np.float32)
        #         output_layer.W = ckpt["W2"].astype(np.float32)
        #         output_layer.b = ckpt["b2"].astype(np.float32)
        #         best_val_acc = float(ckpt["val_acc"][0])
        #         best_val_loss = float(ckpt["val_loss"][0])
        #         best_epoch = int(ckpt["epoch"][0])
        #         print(
        #             f"Đã nạp checkpoint MLP từ {ckpt_file} "
        #             f"(epoch={best_epoch}, val_acc={best_val_acc * 100:.2f}%)"
        #         )
        #     else:
        #         print(f"Checkpoint {ckpt_file} không phải định dạng MLP (W1, W2), bỏ qua nạp lại.")

    print(
        f"Huấn luyện MLP: {n_features} -> {hidden_units} (ReLU) -> {n_classes} | "
        f"epochs={epochs}, batch_size={batch_size}, lr={lr}, l2={l2}"
    )

    for epoch in range(1, epochs + 1):
        batch_losses = []
        for X_batch, y_batch in TrainSet.create_mini_batches(
            data.x_tr, data.y_tr, batch_size=batch_size, shuffle=True
        ):
            # 1. Lan truyền xuôi: Input -> Hidden (ReLU) -> Output (Softmax)
            forward_all(X_batch, input_layer, hidden_layers, output_layer, dropouts)

            # 2. Lan truyền ngược: Output -> Hidden
            backward_and_update(y_batch, hidden_layers, output_layer, dropouts)

            # 3. Cập nhật trọng số
            loss = output_layer.update(lr=lr)
            for hidden_layer in hidden_layers:
                hidden_layer.update(lr=lr)
            batch_losses.append(loss)

        train_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")

        # Đánh giá trên tập validation qua cả 3 tầng
        A1_val = forward_all(data.x_val, input_layer, hidden_layers, output_layer, dropouts, False)
        val_loss, val_acc = output_layer.evaluate(A1_val, data.y_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Lưu checkpoint theo val_acc cao nhất; nếu bằng nhau thì ưu tiên val_loss thấp hơn
        is_better = (val_acc > best_val_acc) or (
            np.isclose(val_acc, best_val_acc) and val_loss < best_val_loss
        )
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            save_checkpoint(ckpt_file, hidden_layer, output_layer, epoch, val_loss, val_acc, history)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:2d}/{epochs} | "
                f"train_loss: {train_loss:.4f} | "
                f"val_loss: {val_loss:.4f} | "
                f"val_acc: {val_acc * 100:.2f}%"
            )

    print(
        f"\nChốt sổ MLP: best_epoch={best_epoch}/{epochs} | "
        f"best_val_acc={best_val_acc * 100:.2f}% | best_val_loss={best_val_loss:.4f}"
    )
    print(f"Đã lưu trọng số tốt nhất tại: {ckpt_file}")

    # Đánh giá ma trận nhầm lẫn trên tập validation bằng đầu ra A1_val từ ReLu
    A1_val = forward_all(data.x_val, input_layer, hidden_layers, output_layer, dropouts, False)
    val_preds = output_layer.predict(A1_val)
    cm = compute_confusion_matrix(data.y_val, val_preds, n_classes=n_classes)
    print_confusion_matrix(cm, label_offset=label_offset, top_k_pairs=5)

    if visualize_boundary:
        output_layer.visualize_random_class_boundary(A1_val, data.y_val)

    return hidden_layers, output_layer, history, cm


if __name__ == "__main__":
    main()