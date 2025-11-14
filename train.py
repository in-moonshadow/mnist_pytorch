#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手写数字识别 - 模块化训练脚本
"""
import warnings
import logging

# 完全禁用所有警告（
warnings.filterwarnings("ignore")

# 设置日志级别，避免冗余信息
logging.getLogger('matplotlib').setLevel(logging.ERROR)
logging.getLogger('PIL').setLevel(logging.ERROR)

# 设置非交互式后端（避免GUI相关警告）
import matplotlib
matplotlib.use('Agg')  

# 现在导入其他模块
import torch
import torch.nn as nn
from tqdm import tqdm

# 导入自定义模块
from dataloader import MNISTLoader
from utils import (
    TrainingConfig, setup_device, ResultLogger,
    TrainingVisualizer, ModelBuilder, TrainingMetrics
)


class DigitTrainer:
    """手写数字识别训练器"""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = setup_device(config.device)
        self.logger = ResultLogger(config.results_base_dir)
        self.visualizer = TrainingVisualizer()
        self.metrics = TrainingMetrics()

        # 训练组件
        self.model = None
        self.criterion = None
        self.optimizer = None
        self.scheduler = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None

        # 训练历史
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'lr': [], 'epoch_times': []
        }

        print(f"训练器初始化完成 - 设备: {self.device}")

    def setup_data(self):
        """设置训练数据"""
        print("设置训练数据...")

        self.train_loader, self.val_loader, self.test_loader = \
            MNISTLoader.create_data_loaders(
                data_dir=self.config.data_dir,
                batch_size=self.config.batch_size,
                val_ratio=self.config.val_ratio,
                num_workers=self.config.num_workers
            )

        return self.train_loader, self.val_loader, self.test_loader

    def setup_model(self):
        """设置模型"""
        print("设置模型...")

        self.model = ModelBuilder.build_model(
            model_type=self.config.model_type,
            num_classes=self.config.num_classes,
            device=self.device
        )

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = ModelBuilder.setup_optimizer(
            self.model,
            optimizer_type=self.config.optimizer,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )

        self.scheduler = ModelBuilder.setup_scheduler(
            self.optimizer,
            scheduler_type=self.config.scheduler,
            step_size=self.config.scheduler_step_size,
            gamma=self.config.scheduler_gamma
        )

        return self.model

    def train_epoch(self, epoch: int) -> dict:
        """训练一个epoch"""
        self.model.train()
        self.metrics.reset()

        train_pbar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1}/{self.config.epochs} [训练]')

        for batch_idx, (images, labels) in enumerate(train_pbar):
            images, labels = images.to(self.device), labels.to(self.device)

            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # 更新指标
            self.metrics.update(loss.item(), outputs, labels)

            # 更新进度条
            if batch_idx % 10 == 0:  # 每10个batch更新一次
                current_metrics = self.metrics.get_metrics()
                train_pbar.set_postfix({
                    'Loss': f'{current_metrics["loss"]:.4f}',
                    'Acc': f'{current_metrics["accuracy"]:.2f}%'
                })

        return self.metrics.get_metrics()

    def validate_epoch(self) -> dict:
        """验证一个epoch"""
        self.model.eval()
        val_metrics = TrainingMetrics()

        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                val_metrics.update(loss.item(), outputs, labels)

        return val_metrics.get_metrics()

    def train(self):
        """执行训练流程"""
        print("开始训练流程...")

        # 创建结果目录
        self.logger.create_run_directory()

        # 保存配置
        self.logger.save_config(self.config.to_dict())

        # 设置数据和模型
        self.setup_data()
        self.setup_model()

        best_val_acc = 0.0

        print(f"\n开始训练 {self.config.epochs} 个epoch...")
        print("-" * 50)

        for epoch in range(self.config.epochs):
            # 训练阶段
            train_metrics = self.train_epoch(epoch)

            # 验证阶段
            val_metrics = self.validate_epoch()

            # 学习率调整
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']

            # 记录历史
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['lr'].append(current_lr)

            # 保存最佳模型
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                self.logger.save_model(
                    self.model.state_dict(),
                    f'model_epoch_{epoch + 1}.pth',
                    is_best=True
                )

            # 定期保存检查点
            if (epoch + 1) % self.config.save_interval == 0:
                self.logger.save_model(
                    self.model.state_dict(),
                    f'checkpoint_epoch_{epoch + 1}.pth'
                )

            print(f"Epoch {epoch + 1}/{self.config.epochs}:")
            print(f"  训练准确率: {train_metrics['accuracy']:.2f}%")
            print(f"  验证准确率: {val_metrics['accuracy']:.2f}%")
            print(f"  学习率: {current_lr:.6f}")
            print("-" * 30)

        # 保存最终模型
        self.logger.save_model(self.model.state_dict(), 'final_model.pth')

        # 记录最终训练信息
        self.history['best_val_accuracy'] = best_val_acc
        self.history['total_training_time'] = (
                self.logger.start_time - self.logger.start_time
        ).total_seconds()  # 这里需要实际计算

        # 保存训练历史
        self.logger.save_training_log(self.history)

        # 生成可视化结果
        self.generate_results()

        print(f"\n🎯 训练完成! 最佳验证准确率: {best_val_acc:.2f}%")
        print(f"📁 所有结果已保存到: {self.logger.run_dir}")

        return self.history

    def generate_results(self):
        """生成训练结果"""
        print("生成训练结果...")

        # 绘制训练历史
        fig = self.visualizer.plot_training_history(self.history)
        self.logger.save_plot(fig, 'training_history.png')

        # 绘制准确率曲线
        fig_acc = self.visualizer.plot_accuracy_curve(self.history)
        self.logger.save_plot(fig_acc, 'accuracy_curve.png')

        # 绘制损失曲线
        fig_loss = self.visualizer.plot_loss_curve(self.history)
        self.logger.save_plot(fig_loss, 'loss_curve.png')

        # 生成训练报告
        self.generate_training_report()

    def generate_training_report(self):
        """生成训练报告"""
        report_content = f"""手写数字识别训练报告
{'=' * 60}

训练配置:
  设备: {self.device}
  批次大小: {self.config.batch_size}
  学习率: {self.config.learning_rate}
  训练周期: {self.config.epochs}
  优化器: {self.config.optimizer}

训练结果:
  最佳验证准确率: {self.history['best_val_accuracy']:.2f}%
  最终训练准确率: {self.history['train_acc'][-1]:.2f}%
  最终验证准确率: {self.history['val_acc'][-1]:.2f}%

各周期详细结果:
{'=' * 60}
"""

        for epoch in range(len(self.history['train_acc'])):
            report_content += f"""Epoch {epoch + 1}:
  训练准确率: {self.history['train_acc'][epoch]:.2f}%
  验证准确率: {self.history['val_acc'][epoch]:.2f}%
  训练损失: {self.history['train_loss'][epoch]:.4f}
  验证损失: {self.history['val_loss'][epoch]:.4f}
  学习率: {self.history['lr'][epoch]:.6f}
{'-' * 30}
"""

        self.logger.save_text_report(report_content, 'training_report.txt')


def main():
    """主函数"""
    print("=" * 60)
    print("手写数字识别 - 模块化训练系统")
    print("=" * 60)

    # 创建训练配置
    config = TrainingConfig(
        data_dir='./data',
        batch_size=128,
        epochs=15,
        learning_rate=0.001,
        device='auto'
    )

    # 创建训练器
    trainer = DigitTrainer(config)

    try:
        # 开始训练
        history = trainer.train()

        print(f"\n训练完成!")
        print(f"最佳验证准确率: {history['best_val_accuracy']:.2f}%")

    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        raise


if __name__ == "__main__":
    main()