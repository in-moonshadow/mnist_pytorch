"""
可视化工具模块 - 修复字体显示问题
"""
import matplotlib
matplotlib.use('Agg')  # 确保使用非交互式后端
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Any, List, Optional
import seaborn as sns
from sklearn.metrics import confusion_matrix
import matplotlib.font_manager as fm
import platform
import os


class TrainingVisualizer:
    """训练可视化工具（修复字体显示问题）"""

    def __init__(self, class_names: Optional[List[str]] = None):
        self.class_names = class_names or [str(i) for i in range(10)]
        self._setup_robust_fonts()

    def _setup_robust_fonts(self):
        """设置健壮的字体配置，解决文字显示问题"""
        # 重置为默认设置
        plt.rcParams.update(plt.rcParamsDefault)

        # 设置安全的字体家族（跨平台兼容）
        safe_fonts = [
            'DejaVu Sans',      # Linux/Mac/Windows通用
            'Arial',            # Windows/Mac通用
            'Helvetica',        # Mac常用
            'Liberation Sans',  # Linux备用
            'Verdana',          # 通用备用
        ]

        # 根据操作系统选择优先级
        system = platform.system()
        if system == 'Windows':
            # 添加中文字体到优先级列表
            safe_fonts = ['Microsoft YaHei', 'SimHei'] + safe_fonts
        elif system == 'Darwin':  # macOS
            safe_fonts = ['PingFang SC', 'Arial'] + safe_fonts
        else:  # Linux
            safe_fonts = ['WenQuanYi Micro Hei', 'DejaVu Sans'] + safe_fonts

        plt.rcParams['font.family'] = safe_fonts
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

        # 增加字体大小提高可读性
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
        plt.rcParams['legend.fontsize'] = 10

        # 设置图形DPI
        plt.rcParams['figure.dpi'] = 100
        plt.rcParams['savefig.dpi'] = 300

        print("✅ 可视化字体设置完成")

    def plot_training_history(self, history: Dict[str, Any], figsize=(15, 10)) -> plt.Figure:
        """绘制训练历史综合图表"""
        # 创建图形和子图
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)

        # 确保有数据可绘制
        if not history.get('train_loss') or not history.get('val_loss'):
            print("⚠️ 训练历史数据不足")
            return fig

        epochs = range(1, len(history['train_loss']) + 1)

        # 1. 损失曲线 - 使用英文标签作为备选
        ax1.plot(epochs, history['train_loss'], label='Training Loss', linewidth=2, color='blue')
        ax1.plot(epochs, history['val_loss'], label='Validation Loss', linewidth=2, color='red')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 准确率曲线 - 使用英文标签作为备选
        ax2.plot(epochs, history['train_acc'], label='Training Accuracy', linewidth=2, color='green')
        ax2.plot(epochs, history['val_acc'], label='Validation Accuracy', linewidth=2, color='orange')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 学习率曲线
        if 'lr' in history:
            ax3.plot(epochs, history['lr'], color='purple', linewidth=2)
            ax3.set_title('Learning Rate')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Learning Rate')
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'No Learning Rate Data',
                    ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Learning Rate')

        # 4. 训练vs验证准确率散点
        ax4.scatter(history['train_acc'], history['val_acc'], alpha=0.6, s=50, color='teal')
        min_acc = min(min(history['train_acc']), min(history['val_acc'])) - 2
        max_acc = max(max(history['train_acc']), max(history['val_acc'])) + 2
        ax4.plot([min_acc, max_acc], [min_acc, max_acc], 'r--', alpha=0.3, linewidth=2)
        ax4.set_title('Training vs Validation Accuracy')
        ax4.set_xlabel('Training Accuracy (%)')
        ax4.set_ylabel('Validation Accuracy (%)')
        ax4.grid(True, alpha=0.3)

        # 添加总训练信息
        best_val_acc = history.get('best_val_accuracy', 0)
        total_time = history.get('total_training_time', 0)

        fig.suptitle(
            f'Training History - Best Val Acc: {best_val_acc:.2f}% | Total Time: {total_time/60:.1f}min',
            fontsize=16, y=0.98
        )

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        return fig

    def plot_accuracy_curve(self, history: Dict[str, Any], figsize=(12, 8)) -> plt.Figure:
        """绘制准确率曲线"""
        fig, ax = plt.subplots(figsize=figsize)

        if not history.get('train_acc') or not history.get('val_acc'):
            ax.text(0.5, 0.5, 'No Accuracy Data',
                   ha='center', va='center', transform=ax.transAxes)
            return fig

        epochs = range(1, len(history['train_acc']) + 1)

        # 绘制准确率曲线 - 使用英文标签
        ax.plot(epochs, history['train_acc'], label='Training Accuracy',
               linewidth=3, color='green', marker='o', markersize=4)
        ax.plot(epochs, history['val_acc'], label='Validation Accuracy',
               linewidth=3, color='orange', marker='s', markersize=4)

        ax.set_title('Training and Validation Accuracy')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy (%)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 添加最佳准确率标注
        best_val_acc = max(history['val_acc']) if history['val_acc'] else 0
        best_epoch = history['val_acc'].index(best_val_acc) + 1 if history['val_acc'] else 0

        if best_epoch > 0:
            ax.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.7, linewidth=1)
            ax.annotate(f'Best: {best_val_acc:.2f}%',
                       xy=(best_epoch, best_val_acc),
                       xytext=(best_epoch+1, best_val_acc-5),
                       arrowprops=dict(arrowstyle='->', color='red'),
                       fontsize=10, color='red')

        plt.tight_layout()
        return fig

    def plot_loss_curve(self, history: Dict[str, Any], figsize=(12, 8)) -> plt.Figure:
        """绘制损失曲线"""
        fig, ax = plt.subplots(figsize=figsize)

        if not history.get('train_loss') or not history.get('val_loss'):
            ax.text(0.5, 0.5, 'No Loss Data',
                   ha='center', va='center', transform=ax.transAxes)
            return fig

        epochs = range(1, len(history['train_loss']) + 1)

        # 绘制损失曲线 - 使用英文标签
        ax.plot(epochs, history['train_loss'], label='Training Loss',
               linewidth=3, color='blue', marker='o', markersize=4)
        ax.plot(epochs, history['val_loss'], label='Validation Loss',
               linewidth=3, color='red', marker='s', markersize=4)

        ax.set_title('Training and Validation Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 添加最佳损失标注
        best_val_loss = min(history['val_loss']) if history['val_loss'] else 0
        best_epoch = history['val_loss'].index(best_val_loss) + 1 if history['val_loss'] else 0

        if best_epoch > 0:
            ax.axvline(x=best_epoch, color='green', linestyle='--', alpha=0.7, linewidth=1)
            ax.annotate(f'Best: {best_val_loss:.4f}',
                       xy=(best_epoch, best_val_loss),
                       xytext=(best_epoch+1, best_val_loss+0.1),
                       arrowprops=dict(arrowstyle='->', color='green'),
                       fontsize=10, color='green')

        plt.tight_layout()
        return fig

    def plot_confusion_matrix(self, y_true: List[int], y_pred: List[int],
                              figsize=(10, 8)) -> plt.Figure:
        """绘制混淆矩阵"""
        if not y_true or not y_pred:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, 'No Confusion Matrix Data',
                   ha='center', va='center', transform=ax.transAxes)
            return fig

        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=figsize)

        # 使用seaborn绘制热力图 - 使用英文标签
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names, ax=ax,
                   cbar_kws={'label': 'Count'})

        ax.set_title('Confusion Matrix - Digit Recognition')
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')

        plt.tight_layout()
        return fig

    def plot_dataset_samples(self, images, labels, num_samples=8, figsize=(16, 3)) -> plt.Figure:
        """绘制数据集样本"""
        if not images or not labels:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, 'No Sample Data',
                   ha='center', va='center', transform=ax.transAxes)
            return fig

        num_samples = min(num_samples, len(images))
        fig, axes = plt.subplots(1, num_samples, figsize=figsize)

        # 如果只有一个样本，确保axes是数组
        if num_samples == 1:
            axes = [axes]

        for i in range(num_samples):
            # 处理图像数据
            if hasattr(images[i], 'numpy'):
                img = images[i].squeeze().numpy()
            else:
                img = images[i].squeeze() if images[i].ndim > 2 else images[i]

            axes[i].imshow(img, cmap='gray')
            axes[i].set_title(f'Label: {labels[i]}', fontsize=10)
            axes[i].axis('off')

        plt.suptitle('Digit Samples', fontsize=14)
        plt.tight_layout()
        return fig


# 辅助函数
def setup_global_fonts():
    """全局字体设置函数"""
    # 创建可视化器实例以设置字体
    visualizer = TrainingVisualizer()
    return visualizer