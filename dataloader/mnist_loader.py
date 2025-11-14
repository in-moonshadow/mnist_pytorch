"""
MNIST数据加载器
"""
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from typing import Tuple, Optional
from .base_loader import BaseDataLoader


class MNISTLoader(BaseDataLoader):
    """MNIST数据加载器"""

    @staticmethod
    def load_dataset(data_dir: str) -> Tuple[Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray]]:
        """加载MNIST数据集"""
        required_files = [
            'train-images-idx3-ubyte', 'train-labels-idx1-ubyte',
            't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte'
        ]

        # 验证文件存在性（简化版，实际需要完整实现）
        for f in required_files:
            if not os.path.exists(os.path.join(data_dir, f)):
                raise FileNotFoundError(f"缺少文件: {f}")

        # 这里应该是实际的MNIST文件解析代码
        # 简化实现，假设文件已正确解析
        def load_mnist_images(filename):
            with open(filename, 'rb') as f:
                data = np.frombuffer(f.read(), np.uint8, offset=16)
            return data.reshape(-1, 28, 28)

        def load_mnist_labels(filename):
            with open(filename, 'rb') as f:
                data = np.frombuffer(f.read(), np.uint8, offset=8)
            return data

        train_images = load_mnist_images(os.path.join(data_dir, 'train-images-idx3-ubyte'))
        train_labels = load_mnist_labels(os.path.join(data_dir, 'train-labels-idx1-ubyte'))
        test_images = load_mnist_images(os.path.join(data_dir, 't10k-images-idx3-ubyte'))
        test_labels = load_mnist_labels(os.path.join(data_dir, 't10k-labels-idx1-ubyte'))

        return (train_images, train_labels), (test_images, test_labels)

    @staticmethod
    def create_data_loaders(data_dir: str, batch_size: int = 64,
                            val_ratio: float = 0.2, num_workers: int = 4
                            ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """创建数据加载器"""
        # 加载数据
        (train_img, train_lbl), (test_img, test_lbl) = MNISTLoader.load_dataset(data_dir)

        # 预处理
        def preprocess(images, labels):
            images = images.astype(np.float32) / 255.0
            images = np.expand_dims(images, 1)  # 添加通道维度
            return torch.from_numpy(images.copy()), torch.from_numpy(labels.copy()).long()

        train_X, train_y = preprocess(train_img, train_lbl)
        test_X, test_y = preprocess(test_img, test_lbl)

        # 创建数据集
        train_dataset = TensorDataset(train_X, train_y)
        test_dataset = TensorDataset(test_X, test_y)

        # 分割验证集
        val_size = int(val_ratio * len(train_dataset))
        train_size = len(train_dataset) - val_size
        train_subset, val_subset = random_split(train_dataset, [train_size, val_size])

        # 创建数据加载器
        train_loader = DataLoader(train_subset, batch_size=batch_size,
                                  shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_subset, batch_size=batch_size,
                                shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_dataset, batch_size=batch_size,
                                 shuffle=False, num_workers=num_workers)

        print(f"数据加载完成:")
        print(f"  训练集: {train_size} 样本")
        print(f"  验证集: {val_size} 样本")
        print(f"  测试集: {len(test_dataset)} 样本")

        return train_loader, val_loader, test_loader