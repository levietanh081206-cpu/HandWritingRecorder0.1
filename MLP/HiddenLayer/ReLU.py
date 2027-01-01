import numpy as np


class ReLu:
    """
    Lớp ẩn kết nối đầy đủ (Dense) với hàm kích hoạt ReLU.
    Hỗ trợ cập nhật bằng cả SGD và Adam, đồng thời giữ nguyên giao diện cũ.
    """

    def __init__(self, in_features: int, out_features: int, l2: float = 1e-4, seed: int = 42):
        self.in_features = in_features
        self.out_features = out_features
        self.l2 = l2
        rng = np.random.default_rng(seed)

        # Khởi tạo He cho ReLU
        std = np.sqrt(2.0 / in_features)
        self.W = rng.normal(0.0, std, size=(in_features, out_features)).astype(np.float32)
        self.b = np.zeros((1, out_features), dtype=np.float32)

        self._last_input = None
        self._last_z = None
        self._grad_W = None
        self._grad_b = None

        # Trạng thái cho Adam optimizer
        self._m_W = np.zeros_like(self.W)
        self._v_W = np.zeros_like(self.W)
        self._m_b = np.zeros_like(self.b)
        self._v_b = np.zeros_like(self.b)
        self._t = 0

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Lan truyền xuôi: A = max(0, X @ W + b)."""
        X_f32 = np.asarray(X, dtype=np.float32)
        self._last_input = X_f32
        z = X_f32 @ self.W + self.b
        self._last_z = z
        return np.maximum(0.0, z).astype(np.float32)

    def backward(self, dA: np.ndarray) -> np.ndarray:
        """Lan truyền ngược qua ReLU, tính gradient theo W, b và trả về dX."""
        if self._last_input is None or self._last_z is None:
            raise RuntimeError("Cần gọi forward() trước khi gọi backward().")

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

    def update_adam(self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        """Cập nhật trọng số bằng Adam (khuyến nghị lr=0.001 để ổn định khi chạy 4 lớp)."""
        self._t += 1

        # Cập nhật moment cho W
        self._m_W = beta1 * self._m_W + (1.0 - beta1) * self._grad_W
        self._v_W = beta2 * self._v_W + (1.0 - beta2) * (self._grad_W ** 2)
        m_W_hat = self._m_W / (1.0 - beta1 ** self._t)
        v_W_hat = self._v_W / (1.0 - beta2 ** self._t)
        self.W -= lr * m_W_hat / (np.sqrt(v_W_hat) + eps)

        # Cập nhật moment cho b
        self._m_b = beta1 * self._m_b + (1.0 - beta1) * self._grad_b
        self._v_b = beta2 * self._v_b + (1.0 - beta2) * (self._grad_b ** 2)
        m_b_hat = self._m_b / (1.0 - beta1 ** self._t)
        v_b_hat = self._v_b / (1.0 - beta2 ** self._t)
        self.b -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

    def get_params(self) -> dict:
        return {"W": self.W.copy(), "b": self.b.copy()}

    def set_params(self, W: np.ndarray, b: np.ndarray):
        self.W = np.asarray(W, dtype=np.float32)
        self.b = np.asarray(b, dtype=np.float32)