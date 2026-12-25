import numpy as np
from resources.RawDataSet import RawDataSet

class TrainSet(RawDataSet):
    def __init__(self):
        super().__init__()
        self.x_tr, self.y_tr, self.x_val, self.y_val = self.stratified_train_val_split(self.x_train, self.y_train)

    def stratified_train_val_split(self, x_train, y_train, val_ratio=0.15, seed=42):
        """
        Tách train / validation giữ nguyên tỷ lệ số mẫu ở từng nhãn lớp.
        """
        rng = np.random.default_rng(seed)
        train_idx_list = []
        val_idx_list = []
    
        unique_classes = np.unique(y_train)
        for cls in unique_classes:
            cls_indices = np.where(y_train == cls)[0]
            shuffled_cls = rng.permutation(cls_indices)
        
            n_val_cls = int(len(shuffled_cls) * val_ratio)
            val_idx_list.append(shuffled_cls[:n_val_cls])
            train_idx_list.append(shuffled_cls[n_val_cls:])
    
            # Gộp và xáo trộn lại thứ tự giữa các lớp
        train_idx = rng.permutation(np.concatenate(train_idx_list))
        val_idx = rng.permutation(np.concatenate(val_idx_list))
    
        return x_train[train_idx], y_train[train_idx], x_train[val_idx], y_train[val_idx]

    def create_mini_batches(X, y, batch_size=64, shuffle=True, seed=None):
        """
        Sinh ra từng lô dữ liệu (X_batch, y_batch) để đưa vào Input Layer.
        X_batch có shape (batch_size, 784), y_batch có shape (batch_size,).
        """
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(indices)

        for start_idx in range(0, n_samples, batch_size):
            batch_idx = indices[start_idx : start_idx + batch_size]
            yield X[batch_idx], y[batch_idx]

