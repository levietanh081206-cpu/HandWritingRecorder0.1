import numpy as np


class Dropout:
    """
    Lớp Inverted Dropout: ngẫu nhiên tắt một tỷ lệ nơ-ron khi training
    và giữ nguyên đầu ra khi đánh giá (training=False).
    """

    def __init__(self, rate: float = 0.1, seed: int = 42):
        if not (0.0 <= rate < 1.0):
            raise ValueError("Dropout rate phải nằm trong khoảng [0.0, 1.0).")
        self.rate = rate
        self.rng = np.random.default_rng(seed)
        self._mask = None

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        X_f32 = np.asarray(X, dtype=np.float32)
        if not training or self.rate == 0.0:
            self._mask = None
            return X_f32

        keep_prob = 1.0 - self.rate
        self._mask = (self.rng.random(X_f32.shape) < keep_prob).astype(np.float32) / keep_prob
        return X_f32 * self._mask

    def backward(self, dA: np.ndarray) -> np.ndarray:
        if self._mask is None:
            return np.asarray(dA, dtype=np.float32)
        return (np.asarray(dA, dtype=np.float32) * self._mask).astype(np.float32)