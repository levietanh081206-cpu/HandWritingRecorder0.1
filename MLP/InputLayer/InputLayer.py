import numpy as np

class InputLayer:
    def __init__(self, n_features=784):
        self.n_features = n_features

    def forward(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)  # Hỗ trợ trường hợp truyền 1 ảnh lẻ (784,)
        if X.shape[1] != self.n_features:
            raise ValueError(f"Kỳ vọng {self.n_features} đặc trưng, nhận được {X.shape[1]}")
        return X