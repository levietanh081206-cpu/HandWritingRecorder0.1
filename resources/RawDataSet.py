import numpy as np
import tensorflow as tf
from typing import Optional, Tuple
import cv2
# from digit_resizer import normalize_digit_image

class RawDataSet:
    def __init__(self):
        # 1. Tải dữ liệu gốc từ TensorFlow
        (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = tf.keras.datasets.mnist.load_data()

        # 2. Chuẩn hóa ảnh cho chữ gần viền
        x_train_normalized = self.normalize_batch(x_train_raw)
        x_test_normalized = self.normalize_batch(x_test_raw)

        # 3. Chuẩn hóa [0, 1] và duỗi 28x28 -> 784
        x_train = (x_train_normalized.astype(np.float32)).reshape(-1, 784)
        x_test = (x_test_normalized.astype(np.float32)).reshape(-1, 784)

        # 4. Ánh xạ nhãn 0..9 -> 0..9 cho lớp đầu ra 10 nơ-ron
        y_train = y_train_raw
        y_test = y_test_raw

        self.x_train = x_train
        self.x_test = x_test
        self.y_train = y_train
        self.y_test = y_test

    def normalize_digit_image(
        self,
        img: np.ndarray,
        target_size: Tuple[int, int] = (28, 28),
        keep_aspect_ratio: bool = True,
        padding: int = 1,
        threshold: Optional[int] = None,
        invert_if_light_bg: bool = True,
        ) -> np.ndarray:
        """
        Chuẩn kích thước ảnh ký tự về target_size và phóng sát bốn biên của ký tự.

        Tham số:
            img: Ảnh đầu vào (numpy array 2D grayscale hoặc 3D BGR/RGB).
            target_size: Kích thước đầu ra (width, height), mặc định (28, 28).
            keep_aspect_ratio:
                - False: Kéo dãn/co trực tiếp bounding box vừa khít 4 biên target_size.
                - True: Giữ nguyên tỷ lệ khung hình, cạnh dài nhất chạm biên ảnh và
                        căn giữa trên nền đen (tránh biến dạng các số mảnh như số 1).
            padding: Số pixel lề trống thêm vào quanh khung cắt trước khi resize (mặc định 0 để sát biên).
            threshold: Ngưỡng nhị phân hóa (0..255). Nếu None sẽ tự động dùng ngưỡng Otsu.
            invert_if_light_bg: Tự động đảo màu nếu ảnh có nền sáng, nét tối (về chuẩn MNIST: nền đen, nét trắng).

        Trả về:
            Ảnh numpy array uint8 kích thước (height, width) đã được chuẩn hóa.
        """
        if img is None or img.size == 0:
            raise ValueError("Ảnh đầu vào rỗng hoặc không hợp lệ.")

        # 1. Chuyển sang ảnh xám (grayscale) nếu là ảnh màu
        if img.ndim == 3:
            if img.shape[2] == 4:
                gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            else:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # Đảm bảo kiểu dữ liệu uint8 trong [0, 255]
        if gray.dtype != np.uint8:
            if gray.max() <= 1.0:
                gray = (np.clip(gray, 0.0, 1.0) * 255).astype(np.uint8)
            else:
                gray = np.clip(gray, 0, 255).astype(np.uint8)

        # 2. Đưa về chuẩn nền đen (0), nét chữ sáng (255) giống MNIST
        if invert_if_light_bg:
            # So sánh giá trị trung bình 4 cạnh viền với giữa ảnh / 127
            border_pixels = np.concatenate([
                gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
            ])
            if np.mean(border_pixels) > 127:
                gray = 255 - gray

        # 3. Nhị phân hóa để tìm chính xác vùng nét chữ (loại bỏ nhiễu nền mờ)
        if threshold is None:
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

        # 4. Tìm hộp bao (bounding box) sát 4 biên của nét chữ
        coords = cv2.findNonZero(mask)
        target_w, target_h = target_size

        if coords is None:
            # Trường hợp ảnh trống hoàn toàn không có nét chữ
            return np.zeros((target_h, target_w), dtype=np.uint8)

        x, y, w, h = cv2.boundingRect(coords)

        # Thêm padding nếu được yêu cầu
        if padding > 0:
            img_h, img_w = gray.shape
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(img_w - x, w + 2 * padding)
            h = min(img_h - y, h + 2 * padding)

        cropped = gray[y : y + h, x : x + w]

        # 5. Resize về kích thước cố định
        # Dùng INTER_AREA khi thu nhỏ và INTER_CUBIC khi phóng to để nét mượt
        interp = cv2.INTER_AREA if (w > target_w or h > target_h) else cv2.INTER_CUBIC

        if not keep_aspect_ratio:
            # Phóng sát cả 4 biên (trên, dưới, trái, phải)
            resized = cv2.resize(cropped, (target_w, target_h), interpolation=interp)
            return resized

        # Giữ nguyên tỷ lệ: cạnh dài nhất chạm sát biên, cạnh còn lại căn giữa
        scale = min(target_w / float(w), target_h / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized_keep = cv2.resize(cropped, (new_w, new_h), interpolation=interp)

        canvas = np.zeros((target_h, target_w), dtype=np.uint8)
        offset_x = (target_w - new_w) // 2
        offset_y = (target_h - new_h) // 2
        canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized_keep
        return canvas


    def normalize_batch(
        self,
        images: np.ndarray,
        target_size: Tuple[int, int] = (28, 28),
        keep_aspect_ratio: bool = True,
        padding: int = 1,
        normalize_0_1: bool = True,
        flatten: bool = True,
    ) -> np.ndarray:
        """
        Chuẩn hóa một tập nhiều ảnh (N, H, W) hoặc (N, H, W, C).
        """
        processed = [
            self.normalize_digit_image(
                img,
                target_size=target_size,
                keep_aspect_ratio=keep_aspect_ratio,
                padding=padding,
            )
            for img in images
        ]
        arr = np.stack(processed, axis=0)

        if normalize_0_1:
            arr = arr.astype(np.float32) / 255.0

        if flatten:
            arr = arr.reshape(arr.shape[0], -1)

        return arr
