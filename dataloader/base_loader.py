"""
基础数据加载器
"""
import os
from abc import ABC, abstractmethod
from typing import Tuple, Any
import numpy as np

class BaseDataLoader(ABC):
    """抽象基础数据加载器"""

    @abstractmethod
    def load_dataset(self, data_dir: str) -> Tuple[Any, Any]:
        """加载数据集"""
        pass

    @abstractmethod
    def preprocess_data(self, data: Any) -> Any:
        """预处理数据"""
        pass

    def validate_data_dir(self, data_dir: str, required_files: list) -> bool:
        """验证数据目录"""
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")

        for file in required_files:
            if not os.path.exists(os.path.join(data_dir, file)):
                raise FileNotFoundError(f"缺少文件: {file}")

        return True