"""
配置管理模块
"""
import torch
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any
from datetime import datetime


@dataclass
class TrainingConfig:
    """训练配置数据类"""
    # 数据配置
    data_dir: str = './data'
    batch_size: int = 128
    val_ratio: float = 0.2
    num_workers: int = 4

    # 模型配置
    num_classes: int = 10
    model_type: str = 'CNN'

    # 训练配置
    epochs: int = 15
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    momentum: float = 0.9

    # 优化器配置
    optimizer: str = 'Adam'
    scheduler: str = 'StepLR'
    scheduler_step_size: int = 5
    scheduler_gamma: float = 0.7

    # 设备配置
    device: str = 'auto'

    # 结果保存配置
    results_base_dir: str = 'results'
    save_interval: int = 5

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

    def save(self, filepath: str):
        """保存配置到JSON文件"""
        config_dict = self.to_dict()
        config_dict['save_time'] = datetime.now().isoformat()

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str) -> 'TrainingConfig':
        """从JSON文件加载配置"""
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)

        # 移除时间戳等元数据
        config_dict = {k: v for k, v in config_dict.items()
                       if not k.endswith('_time') and k != 'save_time'}

        return cls(**config_dict)


def setup_device(device_preference='auto'):
    """
    设置训练设备

    Args:
        device_preference: 设备偏好 ('auto', 'cuda', 'cpu')

    Returns:
        torch.device: 训练设备
    """
    if device_preference == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"✅ 使用GPU: {torch.cuda.get_device_name()}")
        else:
            device = torch.device('cpu')
            print("⚠️  CUDA不可用，使用CPU")
    else:
        device = torch.device(device_preference)
        print(f"使用设备: {device}")

    return device