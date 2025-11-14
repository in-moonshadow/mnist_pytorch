#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手写数字识别 - 智能测试脚本
基于用户提供的图片样式重新设计可视化
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import logging
import json
import random
import argparse
import glob
from datetime import datetime
from tqdm import tqdm
import warnings
import platform

# 禁用警告
warnings.filterwarnings("ignore")
# 设置日志级别，避免冗余信息
logging.getLogger('matplotlib').setLevel(logging.ERROR)
logging.getLogger('PIL').setLevel(logging.ERROR)
# 设置中文字体（关键修复）
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'Verdana']
plt.rcParams['axes.unicode_minus'] = False

# 导入自定义模块
try:
    from models import CNN
    from dataloader import MNISTLoader
    from utils import (
        setup_device, setup_chinese_font,
        TrainingVisualizer, ResultLogger
    )
except ImportError:
    # 备用实现
    class CNN(torch.nn.Module):
        def __init__(self, num_classes=10):
            super(CNN, self).__init__()
            self.conv1 = torch.nn.Conv2d(1, 32, 3, 1)
            self.conv2 = torch.nn.Conv2d(32, 64, 3, 1)
            self.dropout1 = torch.nn.Dropout(0.25)
            self.dropout2 = torch.nn.Dropout(0.5)
            self.fc1 = torch.nn.Linear(9216, 128)
            self.fc2 = torch.nn.Linear(128, num_classes)

        def forward(self, x):
            x = self.conv1(x)
            x = torch.relu(x)
            x = self.conv2(x)
            x = torch.relu(x)
            x = torch.max_pool2d(x, 2)
            x = self.dropout1(x)
            x = torch.flatten(x, 1)
            x = self.fc1(x)
            x = torch.relu(x)
            x = self.dropout2(x)
            x = self.fc2(x)
            return x


    class MNISTLoader:
        @staticmethod
        def load_dataset(data_dir):
            # 简化实现 - 实际使用时需要替换为真实的数据加载逻辑
            return (None, None), (None, None)


    def setup_device(device='auto'):
        if device == 'cuda' and torch.cuda.is_available():
            return torch.device('cuda')
        else:
            return torch.device('cpu')


    def setup_chinese_font():
        pass


    class TrainingVisualizer:
        def __init__(self, class_names):
            self.class_names = class_names


    class ResultLogger:
        pass


class SmartDigitTester:
    """智能手写数字识别测试器 - 基于用户图片样式"""

    def __init__(self, model_path, config_path=None, device='auto'):
        self.device = setup_device(device)
        self.model_path = model_path
        self.config_path = config_path
        self.model = None
        self.test_loader = None
        self.test_dataset = None
        self.class_names = [str(i) for i in range(10)]

        # 设置中文字体
        self._setup_robust_fonts()

        # 初始化工具
        self.visualizer = TrainingVisualizer(self.class_names)
        self.logger = ResultLogger()

        print(f"测试设备: {self.device}")
        print(f"模型路径: {model_path}")

        # 加载配置（如果提供）
        if config_path and os.path.exists(config_path):
            self.config = self._load_config(config_path)
        else:
            self.config = {
                'num_classes': 10,
                'model_type': 'CNN'
            }

    def _setup_robust_fonts(self):
        """设置健壮的字体配置，避免字体警告"""
        # 使用系统安全字体
        safe_fonts = ['DejaVu Sans', 'Arial', 'Helvetica', 'Verdana', 'Liberation Sans']

        # 根据操作系统添加特定字体
        system = platform.system()
        if system == 'Windows':
            safe_fonts = ['Microsoft YaHei', 'SimHei'] + safe_fonts
        elif system == 'Darwin':  # macOS
            safe_fonts = ['PingFang SC', 'Arial'] + safe_fonts
        else:  # Linux
            safe_fonts = ['WenQuanYi Micro Hei', 'DejaVu Sans'] + safe_fonts

        # 设置字体
        plt.rcParams['font.family'] = safe_fonts
        plt.rcParams['axes.unicode_minus'] = False

        # 设置字体大小
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 12
        plt.rcParams['axes.labelsize'] = 10
        plt.rcParams['xtick.labelsize'] = 8
        plt.rcParams['ytick.labelsize'] = 8

        print("✅ 字体设置完成")

    def _load_config(self, config_path):
        """加载训练配置"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            print("✅ 训练配置加载成功")
            return config
        except Exception as e:
            print(f"❌ 配置加载失败: {e}")
            return {}

    def _create_timestamp_dir(self, base_dir):
        """创建带时间戳的专属文件夹"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(base_dir, f"test_{timestamp}")
        os.makedirs(save_dir, exist_ok=True)
        print(f"📁 创建专属测试文件夹: {save_dir}")
        return save_dir

    def load_model(self):
        """加载训练好的模型"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        # 根据配置创建模型
        num_classes = self.config.get('num_classes', 10)
        model_type = self.config.get('model_type', 'CNN')

        if model_type == 'CNN':
            self.model = CNN(num_classes=num_classes)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")

        # 加载权重
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()

        print("✅ 模型加载成功")
        return self.model

    def setup_test_data(self, data_dir='./data', batch_size=64):
        """设置测试数据"""
        print("正在加载测试数据...")

        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")

        # 使用MNISTLoader加载数据
        (_, _), (test_img, test_lbl) = MNISTLoader.load_dataset(data_dir)

        # 预处理
        test_img = test_img.astype(np.float32) / 255.0
        test_img = np.expand_dims(test_img, 1)

        test_X = torch.from_numpy(test_img)
        test_y = torch.from_numpy(test_lbl).long()

        # 创建测试数据集
        self.test_dataset = torch.utils.data.TensorDataset(test_X, test_y)
        self.test_loader = torch.utils.data.DataLoader(
            self.test_dataset, batch_size=batch_size, shuffle=False
        )

        print(f"测试集: {len(self.test_dataset)} 样本")
        return len(self.test_dataset)

    def detect_input_type(self, input_path):
        """自动检测输入类型"""
        if not input_path:
            return "random"

        if os.path.isfile(input_path):
            # 检查文件扩展名
            valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
            if any(input_path.lower().endswith(ext) for ext in valid_extensions):
                return "single_image"
            else:
                raise ValueError(f"不支持的图像格式: {input_path}")

        elif os.path.isdir(input_path):
            return "image_folder"

        else:
            raise ValueError(f"输入路径不存在: {input_path}")

    def test_single_image(self, image_path, save_dir=None):
        """测试单张图像"""
        if self.model is None:
            raise ValueError("请先加载模型")

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")

        try:
            # 加载并预处理图像
            img = Image.open(image_path)
            if img.mode != 'L':
                img = img.convert('L')

            img = img.resize((28, 28))
            img_array = np.array(img, dtype=np.float32) / 255.0

            # 自动检测并反转颜色
            if np.mean(img_array) > 0.5:
                img_array = 1 - img_array

            img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0).to(self.device)

            # 预测
            with torch.no_grad():
                output = self.model(img_tensor)
                probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
                predicted_class = probabilities.argmax()
                confidence = probabilities[predicted_class]

            # 显示结果 - 基于用户图片样式
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))

            # 显示原始图像
            ax1.imshow(Image.open(image_path), cmap='gray')
            ax1.set_title(f'手写数字识别结果: {predicted_class} (置信度: {confidence:.1%})', fontsize=14)
            ax1.axis('off')

            # 显示概率分布 - 水平条形图
            y_pos = np.arange(len(self.class_names))
            bars = ax2.barh(y_pos, probabilities, color='lightblue')
            bars[predicted_class].set_color('green')

            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(self.class_names)
            ax2.set_xlabel('概率')
            ax2.set_title('各类别概率分布', fontsize=12)
            ax2.grid(True, alpha=0.3)

            # 在条形图上添加概率值
            for i, v in enumerate(probabilities):
                ax2.text(v + 0.01, i, f'{v:.1%}', va='center', fontsize=8)

            plt.tight_layout()

            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                plt.savefig(os.path.join(save_dir, 'single_image_test.png'),
                            dpi=300, bbox_inches='tight')
                print(f"✅ 单张图像测试图已保存")

            plt.show()

            result = {
                'image_path': image_path,
                'prediction': predicted_class,
                'confidence': confidence,
                'probabilities': probabilities.tolist(),
                'status': 'success'
            }

            print(f"📸 单张图像测试结果:")
            print(f"   图像路径: {image_path}")
            print(f"   预测数字: {predicted_class}")
            print(f"   置信度: {confidence:.2%}")

            return result

        except Exception as e:
            print(f"❌ 图像测试失败: {e}")
            return {
                'image_path': image_path,
                'prediction': None,
                'confidence': 0,
                'probabilities': [],
                'status': 'error',
                'error': str(e)
            }

    def test_image_folder(self, folder_path, save_dir=None):
        """测试文件夹中的所有图像"""
        if self.model is None:
            raise ValueError("请先加载模型")

        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"文件夹不存在: {folder_path}")

        # 支持的图像格式
        valid_extensions = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.tif')
        image_files = []
        for ext in valid_extensions:
            image_files.extend(glob.glob(os.path.join(folder_path, ext)))
            image_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))

        if not image_files:
            raise ValueError(f"文件夹中没有找到支持的图像文件: {folder_path}")

        print(f"📁 找到 {len(image_files)} 张图像")
        results = []

        for image_path in tqdm(image_files, desc="测试文件夹图像"):
            try:
                result = self.test_single_image(image_path, save_dir=None)
                results.append(result)
            except Exception as e:
                print(f"❌ 测试图像失败 {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'prediction': None,
                    'confidence': 0,
                    'probabilities': [],
                    'status': 'error',
                    'error': str(e)
                })

        # 生成文件夹测试报告
        self._generate_folder_report(results, save_dir)

        return results

    def _generate_folder_report(self, results, save_dir):
        """生成文件夹测试报告"""
        if not save_dir:
            return

        successful_tests = [r for r in results if r['status'] == 'success']
        failed_tests = [r for r in results if r['status'] == 'error']

        report_content = f"""文件夹批量测试报告
{'=' * 60}

测试统计:
  总图像数: {len(results)}
  成功测试: {len(successful_tests)}
  失败测试: {len(failed_tests)}
  成功率: {len(successful_tests) / len(results) * 100:.1f}%

预测分布:
"""
        # 统计预测分布
        predictions = [r['prediction'] for r in successful_tests]
        for digit in range(10):
            count = predictions.count(digit)
            percentage = count / len(successful_tests) * 100 if successful_tests else 0
            report_content += f"  数字 {digit}: {count} 张 ({percentage:.1f}%)\n"

        report_content += f"\n详细结果:\n"
        for i, result in enumerate(successful_tests[:20]):
            report_content += f"{i + 1:2d}. {os.path.basename(result['image_path'])}: "
            report_content += f"预测={result['prediction']}, 置信度={result['confidence']:.2%}\n"

        if len(successful_tests) > 20:
            report_content += f"... 和 {len(successful_tests) - 20} 更多结果\n"

        if failed_tests:
            report_content += f"\n失败图像:\n"
            for fail in failed_tests[:10]:
                report_content += f"  {os.path.basename(fail['image_path'])}: {fail.get('error', '未知错误')}\n"

        # 保存报告
        report_path = os.path.join(save_dir, 'folder_test_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"✅ 文件夹测试报告已保存: {report_path}")

    def test_random_samples(self, num_samples=10, save_dir=None):
        """从测试集中随机抽取样本测试 - 基于用户图片样式重新设计"""
        if self.test_dataset is None:
            raise ValueError("请先设置测试数据")
        if self.model is None:
            raise ValueError("请先加载模型")

        print(f"\n随机测试 {num_samples} 个样本:")
        print("-" * 40)

        # 随机选择样本
        sample_indices = random.sample(range(len(self.test_dataset)), min(num_samples, len(self.test_dataset)))

        images = []
        true_labels = []
        predictions = []
        probabilities_list = []

        self.model.eval()
        with torch.no_grad():
            for idx in sample_indices:
                image, true_label = self.test_dataset[idx]
                images.append(image)
                true_labels.append(true_label.item())

                output = self.model(image.unsqueeze(0).to(self.device))
                prob = torch.softmax(output, dim=1).cpu().numpy()[0]
                pred = prob.argmax()

                predictions.append(pred)
                probabilities_list.append(prob)

        # 创建基于用户图片样式的可视化
        # 上半部分：数字图像，下半部分：概率分布
        fig = plt.figure(figsize=(15, 6))

        # 创建网格布局：2行，num_samples列
        gs = fig.add_gridspec(2, num_samples, height_ratios=[1, 1.5])

        # 上半部分：显示数字图像
        for i in range(num_samples):
            ax_img = fig.add_subplot(gs[0, i])
            img = images[i].squeeze().numpy()
            ax_img.imshow(img, cmap='gray')

            # 根据预测是否正确设置颜色
            color = 'green' if predictions[i] == true_labels[i] else 'red'
            ax_img.set_title(f'Box: {predictions[i]}\nTrue: {true_labels[i]}',
                             color=color, fontsize=10)
            ax_img.axis('off')

        # 下半部分：显示概率分布
        for i in range(num_samples):
            ax_prob = fig.add_subplot(gs[1, i])
            probs = probabilities_list[i]

            # 创建水平条形图
            y_pos = np.arange(len(self.class_names))
            bars = ax_prob.barh(y_pos, probs, color='lightblue')

            # 高亮显示预测结果
            bars[predictions[i]].set_color('green')

            # 如果预测错误，也用红色标出真实值
            if predictions[i] != true_labels[i]:
                bars[true_labels[i]].set_color('red')

            ax_prob.set_yticks(y_pos)
            ax_prob.set_yticklabels(self.class_names, fontsize=8)
            ax_prob.set_xlim(0, 1)
            ax_prob.set_xlabel('Probability', fontsize=8)
            ax_prob.tick_params(axis='x', labelsize=7)

            # 添加置信度标题
            confidence = probs[predictions[i]]
            ax_prob.set_title(f'Confidence: {confidence:.1%}', fontsize=9)

            # 添加概率值标签
            for j, v in enumerate(probs):
                if v > 0.1:  # 只显示较大的概率值
                    ax_prob.text(v + 0.01, j, f'{v:.1%}',
                                 va='center', fontsize=6)

        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            plt.savefig(os.path.join(save_dir, 'random_samples_test.png'),
                        dpi=300, bbox_inches='tight')
            print(f"✅ 随机样本测试图已保存")

        plt.show()

        # 打印结果
        print("\n详细结果:")
        correct_count = 0
        for i in range(num_samples):
            status = "✅ 正确" if predictions[i] == true_labels[i] else "❌ 错误"
            if predictions[i] == true_labels[i]:
                correct_count += 1
            print(f"样本 {i + 1}: {status}")
            print(f"  真实标签: {true_labels[i]}")
            print(f"  预测标签: {predictions[i]}")
            print(f"  置信度: {probabilities_list[i][predictions[i]]:.2%}")
            print("-" * 30)

        accuracy = correct_count / num_samples * 100
        print(f"📊 随机样本测试准确率: {accuracy:.1f}% ({correct_count}/{num_samples})")

        return {
            'predictions': predictions,
            'true_labels': true_labels,
            'accuracy': accuracy,
            'total_samples': num_samples,
            'correct_count': correct_count
        }

    def evaluate_model(self):
        """全面评估模型性能"""
        if self.model is None or self.test_loader is None:
            raise ValueError("请先加载模型和测试数据")

        print("开始全量评估...")

        all_predictions = []
        all_targets = []
        test_correct = 0
        test_total = 0

        self.model.eval()
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="评估进度"):
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = outputs.max(1)

                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()

                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())

        accuracy = 100. * test_correct / test_total
        return accuracy, all_predictions, all_targets

    def auto_test(self, input_path=None, num_random_samples=10, base_save_dir='test_results'):
        """自动检测输入类型并执行相应测试"""
        print("=" * 60)
        print("智能手写数字识别测试系统")
        print("=" * 60)

        # 创建带时间戳的专属文件夹
        save_dir = self._create_timestamp_dir(base_save_dir)

        # 加载模型
        self.load_model()

        # 自动检测输入类型
        input_type = self.detect_input_type(input_path)
        print(f"🔍 检测到输入类型: {input_type}")

        results = {}

        if input_type == "single_image":
            print("🎯 执行单张图像测试")
            results['single_image'] = self.test_single_image(input_path, save_dir)

        elif input_type == "image_folder":
            print("🎯 执行文件夹批量测试")
            results['folder_test'] = self.test_image_folder(input_path, save_dir)

        else:  # random
            print("🎯 执行随机样本测试")
            self.setup_test_data()
            results['random_test'] = self.test_random_samples(num_random_samples, save_dir)

            # 同时进行全量评估
            print("\n" + "=" * 30)
            print("全量测试集评估")
            print("=" * 30)
            accuracy, predictions, targets = self.evaluate_model()
            results['full_evaluation'] = {
                'accuracy': accuracy,
                'predictions': predictions,
                'targets': targets
            }
            print(f"📊 全量测试准确率: {accuracy:.2f}%")

        # 保存汇总报告
        self._save_auto_test_report(results, input_type, save_dir)

        print(f"\n🎯 智能测试完成! 结果已保存到: {save_dir}")
        return results, save_dir

    def _save_auto_test_report(self, results, input_type, save_dir):
        """保存自动测试报告"""
        report_content = f"""智能手写数字识别测试报告
{'=' * 60}

测试信息:
  输入类型: {input_type}
  测试时间: {self._get_current_time()}
  设备: {self.device}

测试结果:
"""

        if input_type == "single_image" and 'single_image' in results:
            result = results['single_image']
            report_content += f"""
单张图像测试:
  图像路径: {result['image_path']}
  预测结果: {result['prediction']}
  置信度: {result['confidence']:.2%}
  状态: {result['status']}
"""

        elif input_type == "image_folder" and 'folder_test' in results:
            folder_results = results['folder_test']
            successful = [r for r in folder_results if r['status'] == 'success']
            report_content += f"""
文件夹批量测试:
  总图像数: {len(folder_results)}
  成功测试: {len(successful)}
  成功率: {len(successful) / len(folder_results) * 100:.1f}%
"""

        elif input_type == "random" and 'random_test' in results:
            random_result = results['random_test']
            full_result = results.get('full_evaluation', {})
            report_content += f"""
随机样本测试:
  测试样本数: {random_result['total_samples']}
  正确样本: {random_result['correct_count']}
  准确率: {random_result['accuracy']:.1f}%
"""
            if full_result:
                report_content += f"""
全量测试集评估:
  总样本数: {len(full_result['targets'])}
  准确率: {full_result['accuracy']:.2f}%
"""

        # 保存报告
        report_path = os.path.join(save_dir, 'auto_test_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"✅ 自动测试报告已保存: {report_path}")

    def _get_current_time(self):
        """获取当前时间字符串"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main():
    """主函数 - 支持智能输入检测和时间戳文件夹"""
    parser = argparse.ArgumentParser(description='智能手写数字识别测试系统')
    parser.add_argument('--model_path', type=str, required=True,
                        help='模型权重文件路径')
    parser.add_argument('--config_path', type=str, default=None,
                        help='训练配置文件路径（可选）')
    parser.add_argument('--input_path', type=str, default=None,
                        help='输入路径：单张图像路径或文件夹路径（可选，不提供则使用随机样本）')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='随机测试样本数量（默认10，仅在无输入路径时使用）')
    parser.add_argument('--base_save_dir', type=str, default='test_results',
                        help='结果保存基础目录（默认test_results）')
    parser.add_argument('--device', type=str, default='auto',
                        help='计算设备: auto/cuda/cpu（默认auto）')

    args = parser.parse_args()

    print("=" * 60)
    print("智能手写数字识别测试系统")
    print("=" * 60)

    # 创建测试器
    tester = SmartDigitTester(
        model_path=args.model_path,
        config_path=args.config_path,
        device=args.device
    )

    try:
        # 执行智能测试
        results, save_dir = tester.auto_test(
            input_path=args.input_path,
            num_random_samples=args.num_samples,
            base_save_dir=args.base_save_dir
        )

        print("🎉 测试完成！")
        print(f"📁 所有结果已保存到专属文件夹: {save_dir}")

    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()