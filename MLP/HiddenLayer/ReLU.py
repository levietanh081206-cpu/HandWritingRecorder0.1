import numpy as np


class ReLu:
    """
    Lớp ẩn kết nối đầy đủ với hàm kích hoạt ReLU.
    Nhận đầu vào shape (batch_size, in_features), trả đầu ra shape (batch_size, out_features).
    """

    def __init__(self, in_features: int, out_features: int, l2: float = 1e-4, seed: int = 42):
        self.in_features = in_features
        self.out_features = out_features
        self.l2 = l2
        rng = np.random.default_rng(seed)

        # Khởi tạo He cho ReLU giúp giữ phương sai kích hoạt ổn định hơn
        std = np.sqrt(2.0 / in_features)
        self.W = rng.normal(0.0, std, size=(in_features, out_features)).astype(np.float32)
        self.b = np.zeros((1, out_features), dtype=np.float32)

        self._last_input = None
        self._last_z = None
        self._grad_W = None
        self._grad_b = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Lan truyền xuôi: A = max(0, X @ W + b)."""
        X_f32 = np.asarray(X, dtype=np.float32)
        self._last_input = X_f32
        z = X_f32 @ self.W + self.b
        self._last_z = z
        return np.maximum(0.0, z).astype(np.float32)

    def backward(self, dA: np.ndarray) -> np.ndarray:
        """
        Lan truyền ngược qua ReLU rồi tính gradient theo W, b và đầu vào dX.
        dA có shape (batch_size, out_features).
        """
        batch_size = self._last_input.shape[0]
        relu_mask = (self._last_z > 0.0).astype(np.float32)
        dZ = np.asarray(dA, dtype=np.float32) * relu_mask

        self._grad_W = self._last_input.T @ dZ + (self.l2 / batch_size) * self.W
        self._grad_b = np.sum(dZ, axis=0, keepdims=True)
        dX = dZ @ self.W.T
        return dX.astype(np.float32)

    def update(self, lr: float = 0.05):
        """Cập nhật trọng số bằng SGD."""
        self.W -= lr * self._grad_W
        self.b -= lr * self._grad_b