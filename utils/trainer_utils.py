"""
训练辅助工具模块
"""
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, Tuple, Optional
from models import CNN


class ModelBuilder:
    """模型构建器"""

    @staticmethod
    def build_model(model_type: str, num_classes: int = 10, device: str = 'cpu') -> nn.Module:
        """构建模型"""
        device = torch.device(device)

        if model_type.lower() == 'cnn':
            model = CNN(num_classes=num_classes)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")

        model = model.to(device)

        # 计算参数数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"模型参数统计:")
        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")

        return model

    @staticmethod
    def setup_optimizer(model: nn.Module, optimizer_type: str = 'Adam',
                        lr: float = 0.001, weight_decay: float = 0.0) -> optim.Optimizer:
        """设置优化器"""
        if optimizer_type.lower() == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type.lower() == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"不支持的优化器: {optimizer_type}")

        return optimizer

    @staticmethod
    def setup_scheduler(optimizer: optim.Optimizer, scheduler_type: str = 'StepLR',
                        step_size: int = 5, gamma: float = 0.7) -> optim.lr_scheduler._LRScheduler:
        """设置学习率调度器"""
        if scheduler_type.lower() == 'steplr':
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_type.lower() == 'reduceonplateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        else:
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

        return scheduler


class TrainingMetrics:
    """训练指标计算器"""

    def __init__(self):
        self.reset()

    def reset(self):
        """重置指标"""
        self.loss = 0.0
        self.correct = 0
        self.total = 0
        self.batch_count = 0

    def update(self, loss: float, outputs: torch.Tensor, labels: torch.Tensor):
        """更新指标"""
        self.loss += loss
        self.batch_count += 1

        _, predicted = outputs.max(1)
        self.total += labels.size(0)
        self.correct += predicted.eq(labels).sum().item()

    def get_metrics(self) -> Dict[str, float]:
        """获取当前指标"""
        if self.batch_count == 0:
            return {'loss': 0.0, 'accuracy': 0.0}

        avg_loss = self.loss / self.batch_count
        accuracy = 100. * self.correct / self.total if self.total > 0 else 0.0

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'correct': self.correct,
            'total': self.total
        }