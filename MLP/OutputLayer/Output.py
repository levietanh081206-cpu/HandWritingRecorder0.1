import numpy as np
import matplotlib.pyplot as plt


def softmax(z: np.ndarray) -> np.ndarray:
    """Tính hàm Softmax ổn định số học theo từng dòng (mỗi mẫu)."""
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def to_one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Chuyển nhãn nguyên (N,) sang dạng one-hot (N, n_classes)."""
    y_int = np.asarray(y, dtype=np.int64).ravel()
    return np.eye(n_classes, dtype=np.float32)[y_int]


def cross_entropy_loss(probs: np.ndarray, y_onehot: np.ndarray, W: np.ndarray = None, l2: float = 0.0) -> float:
    """Tính Cross-Entropy loss kèm thành phần điều chuẩn L2 (nếu có)."""
    eps = 1e-12
    probs_clipped = np.clip(probs, eps, 1.0 - eps)
    ce = -np.mean(np.sum(y_onehot * np.log(probs_clipped), axis=1))
    if W is not None and l2 > 0.0:
        ce += 0.5 * l2 * np.sum(W * W) / y_onehot.shape[0]
    return float(ce)


class OutputLayer:
    """
    Lớp đầu ra tuyến tính + Softmax (baseline không lớp ẩn: 784 -> n_classes).
    Tương thích trực tiếp với đầu ra A0 của InputLayer (shape: (batch_size, n_features), dtype: float32).
    """

    def __init__(self, n_features: int = 784, n_classes: int = 10, l2: float = 1e-4, seed: int = 42):
        self.n_features = n_features
        self.n_classes = n_classes
        self.l2 = l2
        rng = np.random.default_rng(seed)

        # Khởi tạo trọng số nhỏ và bias bằng 0
        self.W = rng.normal(0.0, 0.01, size=(n_features, n_classes)).astype(np.float32)
        self.b = np.zeros((1, n_classes), dtype=np.float32)

        # Lưu tạm cho lan truyền ngược
        self._last_A0 = None
        self._last_probs = None

    def forward(self, A0: np.ndarray) -> np.ndarray:
        """Lan truyền xuôi: trả về xác suất dự đoán shape (batch_size, n_classes)."""
        self._last_A0 = np.asarray(A0, dtype=np.float32)
        logits = self._last_A0 @ self.W + self.b
        self._last_probs = softmax(logits)
        return self._last_probs

    def backward_and_update(self, y_batch: np.ndarray, lr: float = 0.1) -> float:
        """Lan truyền ngược với Softmax + Cross-Entropy và cập nhật trọng số bằng SGD."""
        y_onehot = to_one_hot(y_batch, self.n_classes)
        batch_size = self._last_A0.shape[0]

        loss = cross_entropy_loss(self._last_probs, y_onehot, W=self.W, l2=self.l2)

        # Gradient của CE + Softmax theo logits: (probs - y_onehot) / batch_size
        dlogits = (self._last_probs - y_onehot) / batch_size
        grad_W = self._last_A0.T @ dlogits + (self.l2 / batch_size) * self.W
        grad_b = np.sum(dlogits, axis=0, keepdims=True)

        self.W -= lr * grad_W
        self.b -= lr * grad_b
        return loss

    def backward(self, y_batch: np.ndarray) -> np.ndarray:
        y_onehot = to_one_hot(y_batch, self.n_classes)
        batch_size = self._last_A0.shape[0]
        self._last_loss = cross_entropy_loss(self._last_probs, y_onehot, W=self.W, l2=self.l2)

        dlogits = (self._last_probs - y_onehot) / batch_size
        self._grad_W = self._last_A0.T @ dlogits + (self.l2 / batch_size) * self.W
        self._grad_b = np.sum(dlogits, axis=0, keepdims=True)

        dA0 = dlogits @ self.W.T
        return dA0.astype(np.float32)

    def update(self, lr: float = 0.05) -> float:
        self.W -= lr * self._grad_W
        self.b -= lr * self._grad_b
        return float(self._last_loss)

    def predict(self, A0: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn lớp (0..n_classes-1)."""
        probs = self.forward(A0)
        return np.argmax(probs, axis=1)

    def evaluate(self, A0: np.ndarray, y: np.ndarray):
        """Tính loss và accuracy trên một tập dữ liệu."""
        probs = self.forward(A0)
        y_int = np.asarray(y, dtype=np.int64).ravel()
        y_onehot = to_one_hot(y_int, self.n_classes)
        loss = cross_entropy_loss(probs, y_onehot, W=self.W, l2=self.l2)
        acc = float(np.mean(np.argmax(probs, axis=1) == y_int))
        return loss, acc

    def visualize_random_class_boundary(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        seed: int = None,
        grid_size: int = 250,
    ):
        """
        Chọn ngẫu nhiên 2 lớp đầu ra (c1, c2) và vẽ ranh giới quyết định trực quan.
        Do không gian đặc trưng gốc có 784 chiều, ta chiếu lên mặt phẳng 2D đi qua:
          - Trục hoành (u1): pháp tuyến phân tách trực tiếp (W[:, c2] - W[:, c1])
          - Trục tung (u2): hướng phương sai lớn nhất (PC1) trực giao với u1 trên tập 2 lớp.
        Trên mặt phẳng 2D này, đường ranh giới tuyến tính giữa c1 và c2 hiện ra chính xác,
        không bị méo bởi việc nén chiều tùy tiện.
        """
        y_int = np.asarray(y_val, dtype=np.int64).ravel()
        present_classes = np.unique(y_int)
        if len(present_classes) < 2:
            raise ValueError("Cần ít nhất 2 lớp khác nhau trong dữ liệu để vẽ ranh giới.")

        rng = np.random.default_rng(seed)
        c1, c2 = np.sort(rng.choice(present_classes, size=2, replace=False))

        # Lọc các mẫu thuộc đúng 2 lớp được chọn
        mask = (y_int == c1) | (y_int == c2)
        X_sub = np.asarray(X_val[mask], dtype=np.float32)
        y_sub = y_int[mask]

        # Tính tâm của dữ liệu 2 lớp để làm gốc tọa độ mặt phẳng chiếu
        mean_x = np.mean(X_sub, axis=0)
        X_centered = X_sub - mean_x

        # Trục 1: vector phân tách tuyến tính w_diff = W[:, c2] - W[:, c1]
        w_diff = (self.W[:, c2] - self.W[:, c1]).astype(np.float64)
        b_diff = float(self.b[0, c2] - self.b[0, c1])
        w_norm = np.linalg.norm(w_diff)
        if w_norm < 1e-12:
            raise ValueError("Trọng số giữa 2 lớp trùng nhau, chưa thể vẽ ranh giới.")
        u1 = w_diff / w_norm

        # Trục 2: hướng có phương sai lớn nhất (SVD) trong không gian trực giao với u1
        X_orth = X_centered - np.outer(X_centered @ u1, u1)
        _, _, Vt = np.linalg.svd(X_orth, full_matrices=False)
        u2 = Vt[0]

        # Chiếu dữ liệu 2 lớp lên mặt phẳng (z1, z2)
        z1 = X_centered @ u1
        z2 = X_centered @ u2

        # Tạo lưới 2D trên mặt phẳng (z1, z2)
        pad1 = (z1.max() - z1.min()) * 0.12 + 1e-3
        pad2 = (z2.max() - z2.min()) * 0.12 + 1e-3
        g1 = np.linspace(z1.min() - pad1, z1.max() + pad1, grid_size)
        g2 = np.linspace(z2.min() - pad2, z2.max() + pad2, grid_size)
        Z1, Z2 = np.meshgrid(g1, g2)

        # Với điểm trên mặt phẳng (mean_x + z1*u1 + z2*u2), điểm số phân tách s = (w_diff^T x + b_diff)
        # chỉ phụ thuộc vào z1 vì u2 trực giao với w_diff!
        scores = (Z1 * w_norm) + float(np.dot(w_diff, mean_x) + b_diff)
        # Xác suất P(c2 | x in {c1, c2}) = sigmoid(score)
        prob_c2 = 1.0 / (1.0 + np.exp(-np.clip(scores, -50.0, 50.0)))

        # Vẽ biểu đồ trực quan
        fig, ax = plt.subplots(figsize=(8.5, 6.2))
        contour = ax.contourf(
            Z1, Z2, prob_c2,
            levels=np.linspace(0.0, 1.0, 21),
            cmap="coolwarm",
            alpha=0.55,
        )
        cbar = fig.colorbar(contour, ax=ax)
        cbar.set_label(f"Xác suất P(lớp {c2} | lớp {c1} hoặc {c2})", fontsize=10)

        # Vẽ đường ranh giới quyết định (score = 0 <=> P = 0.5)
        ax.contour(Z1, Z2, scores, levels=[0.0], colors=["black"], linewidths=2.0, linestyles="--")

        # Vẽ các điểm dữ liệu thực của 2 lớp
        idx1 = y_sub == c1
        idx2 = y_sub == c2
        ax.scatter(
            z1[idx1], z2[idx1],
            c="#1f4e79", edgecolor="white", linewidth=0.4, s=28, alpha=0.85,
            label=f"Lớp {c1} ({np.sum(idx1)} mẫu)",
        )
        ax.scatter(
            z1[idx2], z2[idx2],
            c="#b22222", edgecolor="white", linewidth=0.4, s=28, alpha=0.85,
            label=f"Lớp {c2} ({np.sum(idx2)} mẫu)",
        )

        # Tính độ chính xác nhị phân giữa đúng 2 lớp c1, c2
        sub_scores = (z1 * w_norm) + float(np.dot(w_diff, mean_x) + b_diff)
        sub_preds = np.where(sub_scores >= 0.0, c2, c1)
        pair_acc = float(np.mean(sub_preds == y_sub)) * 100.0

        ax.set_title(
            f"Ranh giới quyết định giữa 2 lớp ngẫu nhiên: Lớp {c1} vs Lớp {c2}\n"
            f"(Độ chính xác phân tách cặp: {pair_acc:.2f}% | Đường nét đứt: ranh giới P = 0.5)",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.set_xlabel(f"Trục phân tách tuyến tính (W[:, {c2}] - W[:, {c1}])", fontsize=10)
        ax.set_ylabel("Trục phương sai lớn nhất trực giao (PC1)", fontsize=10)
        ax.legend(loc="best", frameon=True)
        ax.grid(alpha=0.25, linestyle=":")
        plt.tight_layout()
        plt.show()

