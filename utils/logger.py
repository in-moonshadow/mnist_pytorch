"""
日志和结果保存模块
"""
import os
import torch
import json
import shutil
from datetime import datetime
from typing import Dict, Any, Optional
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt


class ResultLogger:
    """训练结果日志记录器"""

    def __init__(self, base_dir='results'):
        self.base_dir = base_dir
        self.run_dir = None
        self.start_time = None

    def create_run_directory(self, run_name: Optional[str] = None):
        """创建按时间戳命名的运行目录"""
        os.makedirs(self.base_dir, exist_ok=True)

        if run_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"training_{timestamp}"

        self.run_dir = os.path.join(self.base_dir, run_name)

        # 创建子目录结构
        subdirs = ['models', 'plots', 'configs', 'logs', 'checkpoints']
        for subdir in subdirs:
            os.makedirs(os.path.join(self.run_dir, subdir), exist_ok=True)

        self.start_time = datetime.now()
        print(f"✅ 创建结果目录: {self.run_dir}")
        return self.run_dir

    def save_config(self, config: Dict[str, Any], filename='training_config.json'):
        """保存训练配置"""
        if self.run_dir is None:
            raise ValueError("请先创建运行目录")

        config_file = os.path.join(self.run_dir, 'configs', filename)
        config_data = config.copy()
        config_data['start_time'] = self.start_time.isoformat()

        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)

        print(f"✅ 训练配置已保存: {config_file}")
        return config_file

    def save_model(self, model_state, filename: str, is_best: bool = False):
        """保存模型权重"""
        if self.run_dir is None:
            raise ValueError("请先创建运行目录")

        model_path = os.path.join(self.run_dir, 'models', filename)
        torch.save(model_state, model_path)

        if is_best:
            best_path = os.path.join(self.run_dir, 'models', 'best_model.pth')
            shutil.copy2(model_path, best_path)
            print(f"✅ 最佳模型已保存: {best_path}")

        print(f"✅ 模型已保存: {model_path}")
        return model_path

    def save_plot(self, fig, filename: str, dpi=300, bbox_inches='tight'):
        """保存图表"""
        if self.run_dir is None:
            raise ValueError("请先创建运行目录")

        plot_path = os.path.join(self.run_dir, 'plots', filename)

        try:
            # 尝试保存图表
            fig.savefig(plot_path, dpi=dpi, bbox_inches=bbox_inches,
                        facecolor='white', edgecolor='none')
            print(f"✅ 图表已保存: {plot_path}")
        except Exception as e:
            print(f"❌ 图表保存失败: {e}")
            # 尝试使用不同的参数保存
            try:
                fig.savefig(plot_path, dpi=150, bbox_inches='tight')
                print(f"✅ 图表已保存（使用低质量）: {plot_path}")
            except Exception as e2:
                print(f"❌ 图表保存完全失败: {e2}")

        plt.close(fig)
        return plot_path

    def save_training_log(self, history: Dict[str, Any], filename='training_log.json'):
        """保存训练日志为JSON"""
        if self.run_dir is None:
            raise ValueError("请先创建运行目录")

        log_file = os.path.join(self.run_dir, 'logs', filename)

        log_data = {
            'start_time': self.start_time.isoformat(),
            'end_time': datetime.now().isoformat(),
            'total_duration': (datetime.now() - self.start_time).total_seconds(),
            'training_history': history
        }

        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)

        print(f"✅ 训练日志已保存: {log_file}")
        return log_file

    def save_text_report(self, content: str, filename: str):
        """保存文本报告"""
        if self.run_dir is None:
            raise ValueError("请先创建运行目录")

        report_file = os.path.join(self.run_dir, 'logs', filename)

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(content)

        print(f"✅ 文本报告已保存: {report_file}")
        return report_file


def setup_chinese_font():
    """设置中文字体"""
    font_candidates = [
        'SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC',
        'WenQuanYi Micro Hei', 'PingFang SC', 'Arial Unicode MS',
        'DejaVu Sans'
    ]

    for font_name in font_candidates:
        if any(font_name in f.name for f in fm.fontManager.ttflist):
            plt.rcParams['font.sans-serif'] = [font_name]
            plt.rcParams['axes.unicode_minus'] = False
            print(f"已设置中文字体：{font_name}")
            return font_name

    print("警告：未找到中文字体，使用默认")
    return None