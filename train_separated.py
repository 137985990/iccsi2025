import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import logging
from typing import Dict, Any, Optional, Tuple
import argparse
from datetime import datetime
import numpy as np
from tqdm import tqdm
import pandas as pd
import time
import json
import glob
import warnings
from scipy import stats
from scipy.spatial.distance import euclidean
from scipy.stats import wasserstein_distance
from sklearn.metrics import mean_squared_error, mean_absolute_error, f1_score, roc_auc_score
from torch.utils.tensorboard.writer import SummaryWriter
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import logging
from typing import Dict, Any, Optional, Tuple
import argparse
from datetime import datetime
import numpy as np

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data import create_data_loaders
from algorithms.multi_channel_rgan import create_multi_channel_rgan_model
from algorithms.multi_channel_itransformer import create_multi_channel_itransformer_model
from algorithms.multi_channel_timemixer import create_multi_channel_timemixer_model
from algorithms.multi_channel_tsautoencoder import create_multi_channel_tsautoencoder_model
from utils import setup_logging, load_config

# 统一的特征列表定义 - 只训练2个特征

EEG_FEATURES = ['alpha_tp9']  # 只训练一个EEG特征
EYE_FEATURES = ['distance_to_eye_center']  # 只训练一个Eye特征


class EarlyStopping:
    """早停机制类"""
    def __init__(self, patience=10, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            if self.restore_best_weights:
                self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                self.restore_checkpoint(model)
            return True
        return False
    
    def save_checkpoint(self, model):
        """保存最佳权重"""
        self.best_weights = {}
        for name, param in model.named_parameters():
            self.best_weights[name] = param.data.clone()
    
    def restore_checkpoint(self, model):
        """恢复最佳权重"""
        if self.best_weights is not None:
            for name, param in model.named_parameters():
                if name in self.best_weights:
                    param.data.copy_(self.best_weights[name])


class RealTimeSummaryWriter:
    """实时总结文件写入器"""
    def __init__(self, summary_type="generation", algorithm=None):
        self.summary_type = summary_type
        self.algorithm = algorithm
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 按算法创建存储目录
        if algorithm:
            storage_dir = f"results/{algorithm}"
            os.makedirs(storage_dir, exist_ok=True)
            self.filename = f"{storage_dir}/summary_{summary_type}_{algorithm}_{timestamp}.json"
        else:
            self.filename = f"summary_{summary_type}_{timestamp}.json"
            
        self.data = {
            "summary_type": summary_type,
            "algorithm": algorithm,
            "timestamp": timestamp,
            "results": {},
            "metadata": {
                "total_algorithms": 0,
                "completed_algorithms": 0,
                "total_datasets": 0,
                "start_time": timestamp
            }
        }
        self._save_to_file()
    
    def update_metadata(self, **kwargs):
        """更新元数据"""
        self.data["metadata"].update(kwargs)
        self._save_to_file()
    
    def add_result(self, algorithm, dataset, task, metrics):
        """添加结果"""
        if algorithm not in self.data["results"]:
            self.data["results"][algorithm] = {}
        if dataset not in self.data["results"][algorithm]:
            self.data["results"][algorithm][dataset] = {}
        
        self.data["results"][algorithm][dataset][task] = {
            "metrics": metrics,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S")
        }
        self._save_to_file()
    
    def add_generation_summary(self, algorithm, task, final_metrics):
        """添加生成模型总结"""
        if algorithm not in self.data["results"]:
            self.data["results"][algorithm] = {}
        
        self.data["results"][algorithm][task] = {
            "final_metrics": final_metrics,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S")
        }
        self._save_to_file()
    
    def add_classification_summary(self, algorithm, dataset, classifier_results):
        """添加分类模型总结"""
        if algorithm not in self.data["results"]:
            self.data["results"][algorithm] = {}
        if dataset not in self.data["results"][algorithm]:
            self.data["results"][algorithm][dataset] = {}
        
        self.data["results"][algorithm][dataset]["classification"] = {
            "results": classifier_results,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S")
        }
        self._save_to_file()
    
    def finalize(self):
        """完成总结"""
        self.data["metadata"]["end_time"] = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.data["metadata"]["status"] = "completed"
        self._save_to_file()
        return self.filename
    
    def _save_to_file(self):
        """保存到文件"""
        try:
            with open(self.filename, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"警告：保存总结文件失败: {e}")


def create_global_summary(all_results, mode):
    """创建全局总结文件"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"global_summary_{mode}_{timestamp}.json"
    
    # 收集所有算法的详细结果
    global_data = {
        "summary_type": f"global_{mode}",
        "timestamp": timestamp,
        "mode": mode,
        "algorithms": list(all_results.keys()),
        "total_algorithms": len(all_results),
        "completed_algorithms": len([r for r in all_results.values() if r['status'] == 'completed']),
        "failed_algorithms": len([r for r in all_results.values() if r['status'] == 'failed']),
        "results": all_results,
        "summary_files": {
            "generation": [],
            "classification": []
        }
    }
    
    # 收集各个算法的详细总结文件
    import glob
    generation_files = glob.glob("summary_generation_*.json")
    classification_files = glob.glob("summary_classification_*.json")
    
    global_data["summary_files"]["generation"] = generation_files
    global_data["summary_files"]["classification"] = classification_files
    
    # 如果存在详细文件，合并其内容
    if generation_files or classification_files:
        global_data["detailed_results"] = {}
        
        # 合并生成模型结果
        for gen_file in generation_files:
            try:
                with open(gen_file, 'r', encoding='utf-8') as f:
                    gen_data = json.load(f)
                    for algorithm, results in gen_data.get("results", {}).items():
                        if algorithm not in global_data["detailed_results"]:
                            global_data["detailed_results"][algorithm] = {}
                        global_data["detailed_results"][algorithm]["generation"] = results
            except Exception as e:
                print(f"警告：读取生成模型文件 {gen_file} 失败: {e}")
        
        # 合并分类模型结果
        for cls_file in classification_files:
            try:
                with open(cls_file, 'r', encoding='utf-8') as f:
                    cls_data = json.load(f)
                    for algorithm, results in cls_data.get("results", {}).items():
                        if algorithm not in global_data["detailed_results"]:
                            global_data["detailed_results"][algorithm] = {}
                        global_data["detailed_results"][algorithm]["classification"] = results
            except Exception as e:
                print(f"警告：读取分类模型文件 {cls_file} 失败: {e}")
    
    # 计算最佳结果统计
    if "detailed_results" in global_data:
        best_results = {
            "generation": {"best_MSE": None, "best_Pearson": None, "best_algorithm": None},
            "classification": {"best_accuracy": None, "best_f1": None, "best_algorithm": None}
        }
        
        for algorithm, results in global_data["detailed_results"].items():
            # 生成模型最佳结果
            if "generation" in results:
                for task, task_results in results["generation"].items():
                    if isinstance(task_results, dict) and "final_metrics" in task_results:
                        metrics = task_results["final_metrics"]
                        if best_results["generation"]["best_MSE"] is None or \
                           metrics.get("MSE", float('inf')) < best_results["generation"]["best_MSE"]:
                            best_results["generation"]["best_MSE"] = metrics.get("MSE")
                            best_results["generation"]["best_algorithm"] = algorithm
                        
                        if best_results["generation"]["best_Pearson"] is None or \
                           metrics.get("Pearson_r", 0) > best_results["generation"]["best_Pearson"]:
                            best_results["generation"]["best_Pearson"] = metrics.get("Pearson_r")
            
            # 分类模型最佳结果
            if "classification" in results:
                for dataset, dataset_results in results["classification"].items():
                    if isinstance(dataset_results, dict) and "classification" in dataset_results:
                        cls_results = dataset_results["classification"]["results"]
                        for classifier_type, metrics in cls_results.items():
                            if isinstance(metrics, dict) and "accuracy" in metrics:
                                if best_results["classification"]["best_accuracy"] is None or \
                                   metrics["accuracy"] > best_results["classification"]["best_accuracy"]:
                                    best_results["classification"]["best_accuracy"] = metrics["accuracy"]
                                    best_results["classification"]["best_algorithm"] = algorithm
                                    
                                if best_results["classification"]["best_f1"] is None or \
                                   metrics.get("f1", 0) > best_results["classification"]["best_f1"]:
                                    best_results["classification"]["best_f1"] = metrics.get("f1")
        
        global_data["best_results"] = best_results
    
    # 保存全局总结
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(global_data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"警告：保存全局总结文件失败: {e}")
        return None
    
    return filename


def save_checkpoint(model, optimizer, epoch, loss, path):
    """保存模型检查点"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)


def load_checkpoint(model, optimizer, path):
    """加载模型检查点"""
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']


class SeparatedTrainer:
    """分离式训练器 - 生成和分类分开训练"""
    
    def __init__(self, config: Dict[str, Any], algorithm: Optional[str] = None):
        self.config = config
        self.algorithm = algorithm
        
        # 在原始数据测试模式下，设置简化的日志

            # 设置日志 - 修复：正确传递日志目录和实验名
        log_dir = f"logs/{algorithm}"
        # 生成带时间戳的实验名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = f"{algorithm}_{timestamp}"
        self.logger = setup_logging(log_dir, experiment_name)
        
        # 设备设置 - 自动选择GPU或CPU
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cuda':
            self.logger.info(f"使用GPU设备: {self.device}")
            self.logger.info(f"GPU名称: {torch.cuda.get_device_name(0)}")
            self.logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            self.logger.warning("CUDA不可用，自动切换到CPU运行。")
        
        # 创建数据加载器
        # 从配置文件中获取数据文件设置
        config_data_files = config.get('data_files', {})
        
        if config_data_files:
            # 直接使用配置文件中的数据文件设置（相对路径）
            data_files = config_data_files
        else:
            # 默认配置：使用默认文件名
            data_files = {
            }
        
        try:
            data_loaders = create_data_loaders(config, data_files)
            
            # 新的分离式数据加载器结构：每个split包含按数据集分离的加载器
            self.train_loaders = data_loaders.get('train', {})  # {'FM': loader, 'OD': loader}
            self.val_loaders = data_loaders.get('val', {})
            self.test_loaders = data_loaders.get('test', {})
            
            # 调试：检查数据加载器返回的数据形状
            for loader_name, loader in self.train_loaders.items():
                if loader is not None:
                    try:
                        batch = next(iter(loader))
                        features = batch[0] if isinstance(batch, (list, tuple)) else batch
                        self.logger.info(f"数据加载器 {loader_name} 返回数据形状: {features.shape}")
                        break  # 只检查第一个有效的loader
                    except Exception as e:
                        self.logger.warning(f"无法检查数据加载器 {loader_name}: {e}")
            
            # 为兼容性保留旧接口，使用FM作为默认
            self.train_loader = self.train_loaders.get('FM')
            self.val_loader = self.val_loaders.get('FM')
            self.test_loader = self.test_loaders.get('FM')
            
            self.logger.info("数据加载器初始化完成")
            
            # 分别显示每个数据集的加载器信息
            for split_name, split_loaders in [('train', self.train_loaders), ('val', self.val_loaders), ('test', self.test_loaders)]:
                if split_loaders:
                    self.logger.info(f"  {split_name}集:")
                    for dataset_type, loader in split_loaders.items():
                        if loader and hasattr(loader, 'dataset'):
                            self.logger.info(f"    {dataset_type}: {len(loader.dataset)} 样本, {len(loader)} 批次")
                        else:
                            self.logger.info(f"    {dataset_type}: 无有效加载器")
                else:
                    self.logger.info(f"  {split_name}集: 无有效加载器")
                    
        except Exception as e:
            self.logger.error(f"数据加载器创建失败: {e}")
            # 设置空的分离式加载器作为fallback
            self.train_loaders = {}
            self.val_loaders = {}
            self.test_loaders = {}
            self.train_loader = None
            self.val_loader = None
            self.test_loader = None
            # 使用备用数据加载器创建方法
            self.train_loader = None
            self.val_loader = None
            self.test_loader = None
        
        # 特征列名定义（总特征维度）
        self.feature_names = [
            'acc_x', 'acc_y', 'acc_z', 'ppg', 'gsr', 'hr', 'skt',

            'alpha_tp9',

            'distance_to_eye_center'
        ]
        
        # 特征分组
        self.common_feature_names = self.feature_names[:7]  # 公共特征
        self.eeg_feature_names = ['alpha_tp9']              # EEG特征
        self.eye_feature_names = ['distance_to_eye_center'] # Eye特征

        if self.algorithm == 'multi_rgan':
            self.model = create_multi_channel_rgan_model(self.config.get('multi_rgan', self.config)).to(self.device)
        elif self.algorithm == 'multi_itransformer':
            self.model = create_multi_channel_itransformer_model(self.config.get('multi_itransformer', self.config)).to(self.device)
        elif self.algorithm == 'multi_timemixer':
            self.model = create_multi_channel_timemixer_model(self.config.get('multi_timemixer', self.config)).to(self.device)
        elif self.algorithm == 'multi_tsautoencoder':
            self.model = create_multi_channel_tsautoencoder_model(self.config.get('multi_tsautoencoder', self.config)).to(self.device)
        else:
            raise ValueError(f"未知的多通道算法: {self.algorithm}")
            
        self.logger.info(f"成功创建多通道模型: {self.algorithm}")
        
        # 优化器和损失函数（仅在有模型时创建）
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.config.get('learning_rate', 0.001))
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        self.mse_criterion = nn.MSELoss()
        self.cls_criterion = nn.CrossEntropyLoss()
        
        # 训练参数 - 需要在日志输出前定义
        # 优先从multi_channel_config读取epochs_per_channel，然后是generation_epochs
        multi_channel_config = self.config.get('multi_channel_config', {})
        epochs_per_channel = multi_channel_config.get('epochs_per_channel', None)
        
        if epochs_per_channel is not None:
            self.generation_epochs = epochs_per_channel
            self.logger.info(f"使用multi_channel_config中的epochs_per_channel: {epochs_per_channel}")
        else:
            self.generation_epochs = self.config.get('generation_epochs', 100)  # 修复：默认100个epoch用于公平对比
            self.logger.info(f"使用配置文件中的generation_epochs: {self.generation_epochs}")
        
        # 通道训练选择参数
        self.train_channels = self.config.get('train_channels', 'both')  # 'eeg', 'eye', 'both'
        if self.train_channels not in ['eeg', 'eye', 'both']:
            self.logger.warning(f"无效的train_channels参数: {self.train_channels}, 使用默认值 'both'")
            self.train_channels = 'both'
        self.logger.info(f"训练通道设置: {self.train_channels}")
        
        # 初始化实时总结写入器 - 修复：传递算法名用于正确的文件存储
        self.generation_summary = RealTimeSummaryWriter("generation", self.algorithm)
        
        # 初始化TensorBoard日志记录器
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.tensorboard_log_dir = f"logs/tensorboard/{self.algorithm}_{timestamp}"
        os.makedirs(self.tensorboard_log_dir, exist_ok=True)
        self.tb_writer = SummaryWriter(log_dir=self.tensorboard_log_dir)
        self.logger.info(f"TensorBoard日志目录: {self.tensorboard_log_dir}")
        
        self.logger.info(f"SeparatedTrainer初始化完成 - 算法: {self.algorithm}")
        self.logger.info(f"生成阶段训练轮数: {self.generation_epochs} (固定轮数无早停)")

        
        # 检查运行模式
        self.run_mode = self.config.get('run_mode', 'train')
        self.test_config = self.config.get('test_config', {})
        self.logger.info(f"运行模式: {self.run_mode}")
        
    def get_loader_for_task(self, task_name: str, split: str = 'train'):

        # 选择对应的split加载器字典
        if split == 'train':
            loaders_dict = self.train_loaders
        elif split == 'val':
            loaders_dict = self.val_loaders
        elif split == 'test':
            loaders_dict = self.test_loaders
        else:
            self.logger.warning(f"未知的split类型: {split}")
            return None
        
        feature_name = task_name.replace('C_to_', '')
        
        if feature_name in EEG_FEATURES:
            # EEG特征使用FM数据集
            return loaders_dict.get('FM')
        elif feature_name in EYE_FEATURES:
            # Eye特征使用OD数据集
            return loaders_dict.get('OD')
        else:
            # 默认使用FM数据集
            self.logger.warning(f"未知的任务类型: {task_name}，使用默认FM数据集")
            return loaders_dict.get('FM')

    def __del__(self):
        """析构函数 - 关闭TensorBoard writer"""
        if hasattr(self, 'tb_writer') and self.tb_writer is not None:
            try:
                self.tb_writer.close()
                self.logger.info("TensorBoard writer已关闭")
            except Exception as e:
                if hasattr(self, 'logger'):
                    self.logger.warning(f"关闭TensorBoard writer时出错: {e}")
    
    def close_tensorboard(self):
        """手动关闭TensorBoard writer"""
        if self.tb_writer is not None:
            try:
                self.tb_writer.close()
                self.tb_writer = None
                self.logger.info("TensorBoard writer已手动关闭")
            except Exception as e:
                self.logger.warning(f"关闭TensorBoard writer时出错: {e}")
    
    def log_metrics_to_tensorboard(self, metrics: Dict[str, float], epoch: int, phase: str, task_name: str = ""):
        """记录指标到TensorBoard"""
        if self.tb_writer is None:
            return
            
        try:
            # 构建标签前缀
            prefix = f"{phase}/{task_name}" if task_name else phase
            
            # 记录各种指标
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.tb_writer.add_scalar(f"{prefix}/{metric_name}", value, epoch)
            
            # 强制刷新
            self.tb_writer.flush()
            
        except Exception as e:
            self.logger.warning(f"记录TensorBoard指标时出错: {e}")
    
    def log_model_parameters_to_tensorboard(self, epoch: int):
        """记录模型参数到TensorBoard"""
        if self.tb_writer is None or self.model is None:
            return
            
        try:
            # 记录参数统计
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    # 参数值统计
                    self.tb_writer.add_histogram(f"Parameters/{name}", param.data, epoch)
                    self.tb_writer.add_scalar(f"Parameters/{name}_mean", param.data.mean().item(), epoch)
                    self.tb_writer.add_scalar(f"Parameters/{name}_std", param.data.std().item(), epoch)
                    
                    # 梯度统计
                    self.tb_writer.add_histogram(f"Gradients/{name}", param.grad, epoch)
                    self.tb_writer.add_scalar(f"Gradients/{name}_mean", param.grad.mean().item(), epoch)
                    self.tb_writer.add_scalar(f"Gradients/{name}_std", param.grad.std().item(), epoch)
                    self.tb_writer.add_scalar(f"Gradients/{name}_norm", param.grad.norm().item(), epoch)
            
            self.tb_writer.flush()
            
        except Exception as e:
            self.logger.warning(f"记录模型参数到TensorBoard时出错: {e}")
    
    def log_learning_rate_to_tensorboard(self, epoch: int):
        """记录学习率到TensorBoard"""
        if self.tb_writer is None or self.optimizer is None:
            return
            
        try:
            # 记录当前学习率
            for i, param_group in enumerate(self.optimizer.param_groups):
                lr = param_group['lr']
                self.tb_writer.add_scalar(f"Learning_Rate/group_{i}", lr, epoch)
            
            self.tb_writer.flush()
            
        except Exception as e:
            self.logger.warning(f"记录学习率到TensorBoard时出错: {e}")
    
    def log_time_series_to_tensorboard(self, original_data: torch.Tensor, generated_data: torch.Tensor, 
                                     epoch: int, tag: str, max_plots: int = 3):
        """记录时间序列对比图到TensorBoard"""
        if self.tb_writer is None:
            return
            
        try:
            import matplotlib.pyplot as plt
            
            # 转换到CPU并处理数据
            original_data = original_data.detach().cpu()
            generated_data = generated_data.detach().cpu()
            
            # 确保数据形状一致
            if original_data.shape != generated_data.shape:
                self.logger.warning(f"数据形状不匹配: 原始{original_data.shape} vs 生成{generated_data.shape}")
                return
            
            # 限制绘制的样本数量
            num_samples = min(max_plots, original_data.shape[0])
            
            for i in range(num_samples):
                fig, axes = plt.subplots(2, 1, figsize=(12, 8))
                
                # 获取单个样本的数据
                orig_sample = original_data[i].squeeze()  # [seq_len] or [seq_len, features]
                gen_sample = generated_data[i].squeeze()   # [seq_len] or [seq_len, features]
                
                # 如果是多特征，只显示第一个特征
                if len(orig_sample.shape) > 1:
                    orig_sample = orig_sample[:, 0]
                    gen_sample = gen_sample[:, 0]
                
                # 绘制原始数据
                axes[0].plot(orig_sample.numpy(), label='Original', color='blue')
                axes[0].set_title(f'{tag} - Sample {i+1} - Original Data')
                axes[0].set_ylabel('Value')
                axes[0].legend()
                axes[0].grid(True)
                
                # 绘制生成数据
                axes[1].plot(gen_sample.numpy(), label='Generated', color='red')
                axes[1].set_title(f'{tag} - Sample {i+1} - Generated Data')
                axes[1].set_xlabel('Time Steps')
                axes[1].set_ylabel('Value')
                axes[1].legend()
                axes[1].grid(True)
                
                plt.tight_layout()
                
                # 记录到TensorBoard
                self.tb_writer.add_figure(f'{tag}/Sample_{i+1}', fig, epoch)
                plt.close(fig)
            
            self.tb_writer.flush()
            
        except ImportError:
            self.logger.warning("matplotlib未安装，无法记录时间序列图")
        except Exception as e:
            self.logger.warning(f"记录时间序列图到TensorBoard时出错: {e}")
    
    def log_loss_distribution_to_tensorboard(self, losses: list, epoch: int, tag: str):
        """记录损失分布到TensorBoard"""
        if self.tb_writer is None or not losses:
            return
            
        try:
            import numpy as np
            
            # 转换为numpy数组
            losses_array = np.array(losses)
            
            # 记录损失的直方图
            self.tb_writer.add_histogram(f'{tag}/Loss_Distribution', losses_array, epoch)
            
            # 记录统计信息
            self.tb_writer.add_scalar(f'{tag}/Loss_Mean', np.mean(losses_array), epoch)
            self.tb_writer.add_scalar(f'{tag}/Loss_Std', np.std(losses_array), epoch)
            self.tb_writer.add_scalar(f'{tag}/Loss_Min', np.min(losses_array), epoch)
            self.tb_writer.add_scalar(f'{tag}/Loss_Max', np.max(losses_array), epoch)
            
            self.tb_writer.flush()
            
        except Exception as e:
            self.logger.warning(f"记录损失分布到TensorBoard时出错: {e}")
    
    def get_feature_indices(self, feature_names_list):
        """根据特征名列表获取对应的索引"""
        return [self.feature_names.index(name) for name in feature_names_list if name in self.feature_names]
    
    def get_common_indices(self):
        """获取公共特征的索引"""
        return self.get_feature_indices(self.common_feature_names)
    
    def get_eeg_indices(self):
        """获取EEG特征的索引"""
        return self.get_feature_indices(self.eeg_feature_names)
    
    def get_eye_indices(self):
        """获取Eye特征的索引"""
        return self.get_feature_indices(self.eye_feature_names)
    
    def test_models(self):
        """测试模式：加载已训练的模型并进行评估"""
        self.logger.info("="*60)
        self.logger.info("开始测试模式")
        self.logger.info("="*60)
        
        # 设置为测试模式
        self.run_mode = 'test'
        
        # 检查检查点目录
        checkpoint_dir = self.test_config.get('checkpoint_dir', 'checkpoints')
        if not os.path.exists(checkpoint_dir):
            self.logger.error(f"检查点目录不存在: {checkpoint_dir}")
            return
        
        # 获取要测试的算法列表
        # 如果通过命令行指定了算法，只测试该算法
        test_algorithms = [self.algorithm]  # 只测试当前指定的算法
        
        all_test_results = {}
        
        for algorithm in test_algorithms:
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"测试算法: {algorithm}")
            self.logger.info(f"{'='*60}")
            
            algorithm_checkpoint_dir = os.path.join(checkpoint_dir, algorithm)
            
            if not os.path.exists(algorithm_checkpoint_dir):
                self.logger.error(f"算法检查点目录不存在: {algorithm_checkpoint_dir}")
                return {}
            
            # 使用当前trainer测试指定算法
            test_results = self._run_single_algorithm_test(algorithm_checkpoint_dir)
            all_test_results[algorithm] = test_results
        
        # 生成综合测试报告
        self._generate_comprehensive_test_report(all_test_results)
        
        return all_test_results
    
    def _run_single_algorithm_test(self, algorithm_checkpoint_dir):
        """运行单个算法的完整测试流程"""
        self.logger.info(f"从目录加载模型: {algorithm_checkpoint_dir}")
        
        # 阶段1：加载模型
        self.logger.info("阶段1：加载已训练的模型")
        self.load_multi_channel_models(algorithm_checkpoint_dir)
        
        # 阶段2：模型在自己的测试数据集上生成并评估
        self.logger.info("\n阶段2：在测试数据集上生成和评估")
        generation_test_results = self.run_generation_tests()
        
        # 阶段3：跨模态生成测试
        self.logger.info("\n阶段3：跨模态生成测试")
        cross_modal_results = self.run_cross_modal_tests()
        
        # 阶段4：分类测试
        self.logger.info("\n阶段4：增强特征分类测试")
        classification_results = self.run_enhanced_classification_tests()
        
        # 测试结果
        test_results = {
            'generation': generation_test_results,
            'cross_modal': cross_modal_results,
            'classification': classification_results
        }
        
        return test_results
    
    def run_cross_modal_tests(self):
        """运行跨模态生成测试"""
        cross_modal_results = {}
        
        # Eye模型应用在FM数据上（7个特征生成1个Eye特征）
        self.logger.info("测试：Eye模型在FM数据上生成Eye特征")
        fm_test_loader = self.test_loaders.get('FM')
        if fm_test_loader:
            eye_on_fm_metrics = self.evaluate_cross_modal_generation(
                fm_test_loader, 'Eye_1', 'distance_to_eye_center'
            )
            cross_modal_results['Eye_on_FM'] = eye_on_fm_metrics
            self.logger.info(f"Eye模型在FM数据上的生成指标: MSE={eye_on_fm_metrics.get('MSE', 0):.6f}")
        
        # EEG模型应用在OD数据上（7个特征生成1个EEG特征）
        self.logger.info("测试：EEG模型在OD数据上生成EEG特征")
        od_test_loader = self.test_loaders.get('OD')
        if od_test_loader:
            eeg_on_od_metrics = self.evaluate_cross_modal_generation(
                od_test_loader, 'EEG_1', 'alpha_tp9'
            )
            cross_modal_results['EEG_on_OD'] = eeg_on_od_metrics
            self.logger.info(f"EEG模型在OD数据上的生成指标: MSE={eeg_on_od_metrics.get('MSE', 0):.6f}")
        
        return cross_modal_results
    
    def evaluate_cross_modal_generation(self, test_loader, channel_name, target_feature):
        """评估跨模态生成性能"""
        all_generated = []
        all_targets = []
        
        self.model.eval()
        
        # 首先检查模型是否有指定的通道
        self.logger.info(f"检查跨模态生成: 目标通道 {channel_name}, 目标特征 {target_feature}")
        
        # 检查模型结构
        if hasattr(self.model, 'channel_models'):
            available_channels = list(self.model.channel_models.keys())
            self.logger.info(f"可用通道: {available_channels}")
            if channel_name not in available_channels:
                self.logger.warning(f"通道 {channel_name} 不在可用通道列表中")
                return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0}
        else:
            self.logger.warning(f"模型没有 channel_models 属性")
            return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0}
        
        generation_count = 0
        total_batches = min(50, len(test_loader))
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                if batch_idx >= total_batches:
                    break
                    
                # 获取输入数据（前7个公共特征）
                if isinstance(batch, (list, tuple)) and len(batch) >= 5:
                    features, labels, indices_lists, is_real_masks, source_datasets = batch
                else:
                    features = batch[0] if isinstance(batch, (list, tuple)) else batch
                    source_datasets = ['Unknown'] * features.shape[0]
                
                features = features.to(self.device)
                batch_size = features.shape[0]
                
                for i in range(batch_size):
                    # 提取公共特征（前7个）
                    sample_features = features[i:i+1]  # [1, T, F]
                    common_features = sample_features[:, :, :7]  # [1, T, 7]
                    
                    try:
                        # 生成目标特征
                        generated = self.model(common_features, channel_name)
                        
                        if generated is not None and isinstance(generated, torch.Tensor):
                            # 生成的数据应该具有合理的统计特性
                            gen_mean = generated.mean().item()
                            gen_std = generated.std().item()
                            gen_min = generated.min().item()
                            gen_max = generated.max().item()
                            
                            # 检查生成数据是否合理（不是全零、有变化）
                            is_valid = (gen_std > 1e-6 and not torch.isnan(generated).any() and 
                                      not torch.isinf(generated).any())
                            
                            if is_valid:
                                all_generated.append(generated.cpu())
                                # 创建目标占位符（用于形状匹配）
                                target_placeholder = torch.zeros_like(generated.cpu())
                                all_targets.append(target_placeholder)
                                generation_count += 1
                            
                            if generation_count <= 5:  # 只记录前几个样本的详细信息
                                self.logger.debug(f"跨模态生成 {channel_name}: mean={gen_mean:.4f}, std={gen_std:.4f}, "
                                                f"range=[{gen_min:.4f}, {gen_max:.4f}], valid={is_valid}")
                        else:
                            self.logger.debug(f"生成结果为空或格式错误: {type(generated)}")
                        
                    except Exception as e:
                        self.logger.debug(f"跨模态生成失败 {channel_name} (样本{i}): {e}")
                        continue
                
                # 每10个批次报告一次进度
                if (batch_idx + 1) % 10 == 0:
                    self.logger.info(f"跨模态生成进度: {batch_idx + 1}/{total_batches} 批次, 有效生成数: {generation_count}")
        
        self.logger.info(f"跨模态生成完成: 总共生成 {generation_count} 个有效样本")
        
        if all_generated and generation_count > 0:
            generated_tensor = torch.cat(all_generated, dim=0)
            target_tensor = torch.cat(all_targets, dim=0)
            
            # 计算DTW和Wasserstein距离
            from scipy.spatial.distance import euclidean
            from scipy import stats
            import numpy as np
            
            # 简化DTW计算
            def simple_dtw(x, y):
                """简化的DTW计算"""
                # 确保输入是1D序列
                if len(x.shape) > 1:
                    x = x.flatten()
                if len(y.shape) > 1:
                    y = y.flatten()
                    
                n, m = len(x), len(y)
                dtw_matrix = np.full((n + 1, m + 1), np.inf)
                dtw_matrix[0, 0] = 0
                
                for i in range(1, n + 1):
                    for j in range(1, m + 1):
                        cost = abs(x[i-1] - y[j-1])  # 使用简单的绝对差代替euclidean
                        dtw_matrix[i, j] = cost + min(dtw_matrix[i-1, j],
                                                     dtw_matrix[i, j-1],
                                                     dtw_matrix[i-1, j-1])
                return dtw_matrix[n, m]
            
            # 转换为numpy数组进行计算
            gen_np = generated_tensor.detach().cpu().numpy()
            target_np = target_tensor.detach().cpu().numpy()
            
            # 计算DTW距离（平均值）
            dtw_distances = []
            sample_size = min(20, len(gen_np), len(target_np))  # 限制样本数量以减少计算时间
            for i in range(sample_size):
                dtw_dist = simple_dtw(gen_np[i], target_np[i])
                dtw_distances.append(dtw_dist)
            
            avg_dtw = np.mean(dtw_distances) if dtw_distances else 0.0
            
            # 计算Wasserstein距离（每个时间步的平均值）
            wasserstein_distances = []
            for t in range(gen_np.shape[1]):  # 对每个时间步
                gen_values = gen_np[:, t].flatten()
                target_values = target_np[:, t].flatten()
                wasserstein_dist = stats.wasserstein_distance(gen_values, target_values)
                wasserstein_distances.append(wasserstein_dist)
            
            avg_wasserstein = np.mean(wasserstein_distances) if wasserstein_distances else 0.0
            
            # 计算生成数据的统计特性指标
            gen_stats = {
                'MSE': 0.0,  # 跨模态测试中MSE不适用，设为0
                'MAE': 0.0,  # 跨模态测试中MAE不适用，设为0  
                'Pearson_r': 0.0,  # 跨模态测试中Pearson不适用，设为0
                'DTW': avg_dtw,  # 实际DTW距离
                'Wasserstein': avg_wasserstein,  # 实际Wasserstein距离
                'Generated_Mean': float(generated_tensor.mean()),
                'Generated_Std': float(generated_tensor.std()),
                'Generated_Min': float(generated_tensor.min()),
                'Generated_Max': float(generated_tensor.max()),
                'Sample_Count': generated_tensor.shape[0],
                'Sequence_Length': generated_tensor.shape[1],
                'Feature_Dim': generated_tensor.shape[2],
                'Data_Validity': float((~torch.isnan(generated_tensor)).all()),
                'Std_to_Mean_Ratio': float(generated_tensor.std() / (abs(generated_tensor.mean()) + 1e-8))
            }
            
            self.logger.info(f"跨模态生成统计 {channel_name}:")
            self.logger.info(f"  样本数: {gen_stats['Sample_Count']}")
            self.logger.info(f"  均值: {gen_stats['Generated_Mean']:.6f}")
            self.logger.info(f"  标准差: {gen_stats['Generated_Std']:.6f}")
            self.logger.info(f"  数据范围: [{gen_stats['Generated_Min']:.6f}, {gen_stats['Generated_Max']:.6f}]")
            self.logger.info(f"  数据有效性: {gen_stats['Data_Validity']:.2f}")
            
            return gen_stats
        else:
            self.logger.warning(f"跨模态生成 {channel_name} 没有产生有效数据")
            return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0,
                   'Sample_Count': 0, 'Generated_Mean': 0.0, 'Generated_Std': 0.0, 
                   'Generated_Min': 0.0, 'Generated_Max': 0.0, 'Data_Validity': 0.0}
    
    def run_enhanced_classification_tests(self):
        """运行增强特征的分类测试"""
        classification_results = {}
        
        # 为FM数据生成完整的9维特征并进行分类
        self.logger.info("测试：FM数据增强特征分类")
        fm_classification_metrics = self.test_enhanced_classification('FM')
        classification_results['FM_Enhanced'] = fm_classification_metrics
        
        # 为OD数据生成完整的9维特征并进行分类
        self.logger.info("测试：OD数据增强特征分类")
        od_classification_metrics = self.test_enhanced_classification('OD')
        classification_results['OD_Enhanced'] = od_classification_metrics
        
        return classification_results
    
    def test_enhanced_classification(self, dataset_name):
        """测试增强特征的分类性能"""
        test_loader = self.test_loaders.get(dataset_name)
        if not test_loader:
            self.logger.warning(f"无法获取{dataset_name}的测试数据加载器")
            return {'accuracy': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
        
        self.logger.info(f"开始 {dataset_name} 数据集的增强特征分类测试")
        
        # 收集增强特征数据
        enhanced_features_list = []
        labels_list = []
        
        self.model.eval()
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                if batch_idx >= 50:  # 限制测试样本数量以加速
                    break
                
                # 调试：打印batch结构
                if batch_idx == 0:
                    self.logger.info(f"Batch结构调试:")
                    self.logger.info(f"  - batch类型: {type(batch)}")
                    self.logger.info(f"  - batch长度: {len(batch) if hasattr(batch, '__len__') else 'N/A'}")
                    if isinstance(batch, (list, tuple)):
                        for i, item in enumerate(batch):
                            if hasattr(item, 'shape'):
                                self.logger.info(f"  - batch[{i}]形状: {item.shape}")
                            else:
                                self.logger.info(f"  - batch[{i}]类型: {type(item)}")
                
                # 解析批次数据
                if isinstance(batch, (list, tuple)) and len(batch) >= 5:
                    features, labels, indices_lists, is_real_masks, source_datasets = batch
                    self.logger.debug(f"正常解析: features={features.shape}, labels={labels.shape}")
                elif isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    features, labels = batch[0], batch[1]
                    self.logger.debug(f"简化解析: features={features.shape}, labels={labels.shape}")
                else:
                    features = batch[0] if isinstance(batch, (list, tuple)) else batch
                    # 基于某些特征的统计特性创建标签
                    feature_mean = features.mean(dim=1).mean(dim=1)  # [B] - 每个样本的平均值
                    median_val = feature_mean.median()
                    labels = (feature_mean > median_val).float()  # 基于中位数分为两类
                    self.logger.warning(f"生成人工标签: features={features.shape}, labels={labels.shape}")
                
                features = features.to(self.device)
                batch_size = features.shape[0]
                
                for i in range(batch_size):
                    try:
                        # 1. 获取原始特征
                        sample_features = features[i:i+1]  # [1, T, F]
                        common_features = sample_features[:, :, :7]  # [1, T, 7] - 前7列公共特征
                        
                        # 2. 根据数据集类型进行特征拼接
                        if dataset_name == 'FM':
                            # FM数据集：7公共特征 + 原有EEG特征(第8列) + 生成的Eye特征
                            original_eeg = sample_features[:, :, 7:8]  # [1, T, 1] - 原有EEG特征
                            
                            # 生成Eye特征
                            if hasattr(self.model, 'channel_models') and 'Eye_1' in self.model.channel_models:
                                generated_eye = self.model(common_features, 'Eye_1')  # [1, T, 1]
                            else:
                                generated_eye = torch.zeros(1, common_features.shape[1], 1).to(self.device)
                            
                            # 拼接: 7公共 + 1原有EEG + 1生成Eye = 9维
                            enhanced_features = torch.cat([
                                common_features,    # [1, T, 7] 
                                original_eeg,       # [1, T, 1] - 原有EEG
                                generated_eye       # [1, T, 1] - 生成Eye
                            ], dim=2)  # [1, T, 9]
                            
                        elif dataset_name == 'OD':
                            # OD数据集：7公共特征 + 生成的EEG特征 + 原有Eye特征(第8列)
                            original_eye = sample_features[:, :, 7:8]  # [1, T, 1] - 原有Eye特征
                            
                            # 生成EEG特征
                            if hasattr(self.model, 'channel_models') and 'EEG_1' in self.model.channel_models:
                                generated_eeg = self.model(common_features, 'EEG_1')  # [1, T, 1]
                            else:
                                generated_eeg = torch.zeros(1, common_features.shape[1], 1).to(self.device)
                            
                            # 拼接: 7公共 + 1生成EEG + 1原有Eye = 9维
                            enhanced_features = torch.cat([
                                common_features,    # [1, T, 7] 
                                generated_eeg,      # [1, T, 1] - 生成EEG
                                original_eye        # [1, T, 1] - 原有Eye
                            ], dim=2)  # [1, T, 9]
                            
                        else:
                            self.logger.warning(f"未知数据集类型: {dataset_name}")
                            continue
                        
                        enhanced_features_list.append(enhanced_features.squeeze(0).cpu())  # [T, 9]
                        labels_list.append(labels[i].cpu())
                        
                        if len(enhanced_features_list) % 10 == 0:
                            self.logger.debug(f"已处理 {len(enhanced_features_list)} 个{dataset_name}增强特征样本")
                    
                    except Exception as e:
                        self.logger.warning(f"{dataset_name}增强特征生成失败: {e}")
                        continue
        
        if not enhanced_features_list:
            self.logger.warning(f"{dataset_name} 没有生成任何增强特征")
            return {'accuracy': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
        
        # 转换为张量
        enhanced_features_tensor = torch.stack(enhanced_features_list)  # [N, T, 9]
        labels_tensor = torch.stack(labels_list)  # [N]
        
        # 计算特征组成统计
        feature_stats = {
            'common_features': enhanced_features_tensor[:, :, :7],  # 公共特征
            'second_feature': enhanced_features_tensor[:, :, 7:8],  # 第8维特征
            'third_feature': enhanced_features_tensor[:, :, 8:9]    # 第9维特征
        }
        
        if dataset_name == 'FM':
            self.logger.info(f"FM数据增强特征组成: 7公共特征 + 1原有EEG特征 + 1生成Eye特征")
            self.logger.info(f"  - EEG特征(第8维)统计: 均值={feature_stats['second_feature'].mean():.4f}, 标准差={feature_stats['second_feature'].std():.4f}")
            self.logger.info(f"  - 生成Eye特征(第9维)统计: 均值={feature_stats['third_feature'].mean():.4f}, 标准差={feature_stats['third_feature'].std():.4f}")
        elif dataset_name == 'OD':
            self.logger.info(f"OD数据增强特征组成: 7公共特征 + 1生成EEG特征 + 1原有Eye特征")
            self.logger.info(f"  - 生成EEG特征(第8维)统计: 均值={feature_stats['second_feature'].mean():.4f}, 标准差={feature_stats['second_feature'].std():.4f}")
            self.logger.info(f"  - Eye特征(第9维)统计: 均值={feature_stats['third_feature'].mean():.4f}, 标准差={feature_stats['third_feature'].std():.4f}")
        
        self.logger.info(f"增强特征数据准备完成: {enhanced_features_tensor.shape}, 标签: {labels_tensor.shape}")
        self.logger.info(f"标签分布: {torch.bincount(labels_tensor.long())}")
        
        # 5. 使用4种分类算法进行测试
        classification_results = {}
        classifiers = {
            'MLP': MLPClassifier(input_channels=9, num_classes=2, seq_len=enhanced_features_tensor.shape[1]),
            'CNN': CNNClassifier(input_channels=9, num_classes=2),
            'Transformer': TransformerClassifier(input_channels=9, num_classes=2),
            'LSTM': LSTMClassifier(input_channels=9, num_classes=2)
        }
        
        for clf_name, classifier in classifiers.items():
            self.logger.info(f"测试 {clf_name} 分类器...")
            try:
                # 快速测试分类器性能
                classifier_results = self._test_single_classifier(
                    classifier, enhanced_features_tensor, labels_tensor, clf_name
                )
                classification_results[clf_name] = classifier_results
                
                self.logger.info(f"{clf_name} 分类结果: "
                               f"准确率={classifier_results.get('accuracy', 0):.4f}, "
                               f"F1={classifier_results.get('f1', 0):.4f}")
            
            except Exception as e:
                self.logger.warning(f"{clf_name} 分类器测试失败: {e}")
                classification_results[clf_name] = {
                    'accuracy': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'error': str(e)
                }
        
        # 计算平均性能
        avg_accuracy = np.mean([r.get('accuracy', 0) for r in classification_results.values()])
        avg_f1 = np.mean([r.get('f1', 0) for r in classification_results.values()])
        
        classification_results['Average'] = {
            'accuracy': avg_accuracy,
            'f1': avg_f1,
            'total_samples': len(enhanced_features_list),
            'feature_dim': enhanced_features_tensor.shape[2]
        }
        
        self.logger.info(f"{dataset_name} 增强特征分类测试完成，平均准确率: {avg_accuracy:.4f}")
        return classification_results
    
    def _test_single_classifier(self, classifier, features, labels, clf_name):
        """测试单个分类器"""
        try:
            classifier = classifier.to(self.device)
            features = features.to(self.device)
            labels = labels.to(self.device)
            
            # 检查标签分布并进行配平
            unique_labels, counts = torch.unique(labels, return_counts=True)
            self.logger.debug(f"原始标签分布: {dict(zip(unique_labels.cpu().numpy(), counts.cpu().numpy()))}")
            
            # 数据配平：下采样到最小类别的数量
            if len(unique_labels) >= 2:
                min_count = counts.min().item()
                balanced_indices = []
                
                for label_val in unique_labels:
                    label_indices = torch.where(labels == label_val)[0]
                    # 随机选择min_count个样本
                    if len(label_indices) > min_count:
                        perm = torch.randperm(len(label_indices))[:min_count]
                        selected_indices = label_indices[perm]
                    else:
                        selected_indices = label_indices
                    balanced_indices.append(selected_indices)
                
                # 合并并打乱
                balanced_indices = torch.cat(balanced_indices)
                perm = torch.randperm(len(balanced_indices))
                balanced_indices = balanced_indices[perm]
                
                # 重新获取平衡后的数据
                features = features[balanced_indices]
                labels = labels[balanced_indices]
                
                # 检查配平后的分布
                unique_labels, counts = torch.unique(labels, return_counts=True)
                self.logger.debug(f"配平后标签分布: {dict(zip(unique_labels.cpu().numpy(), counts.cpu().numpy()))}")
            
            # 创建训练/测试分割
            n_samples = features.shape[0]
            n_train = int(0.8 * n_samples)
            
            train_features = features[:n_train]
            train_labels = labels[:n_train]
            test_features = features[n_train:]
            test_labels = labels[n_train:]
            
            if len(test_features) == 0:
                return {'accuracy': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'error': 'No test data'}
            
            # 快速训练（只训练几个epoch）
            optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
            criterion = nn.BCELoss()  # 二分类使用BCELoss
            
            classifier.train()
            for epoch in range(10):  # 增加训练轮次
                optimizer.zero_grad()
                outputs = classifier(train_features).squeeze()  # [B, 1] -> [B]
                
                # 确保标签是浮点型用于BCELoss
                train_labels_float = train_labels.float()
                loss = criterion(outputs, train_labels_float)
                loss.backward()
                optimizer.step()
            
            # 测试
            classifier.eval()
            with torch.no_grad():
                test_outputs = classifier(test_features).squeeze()  # [B, 1] -> [B]
                predicted = (test_outputs > 0.5).float()  # 二分类阈值
                
                test_labels_float = test_labels.float()
                accuracy = (predicted == test_labels_float).float().mean().item()
                
                # 计算其他指标
                try:
                    from sklearn.metrics import f1_score, precision_score, recall_score
                    pred_np = predicted.cpu().numpy()
                    labels_np = test_labels_float.cpu().numpy()
                    
                    f1 = f1_score(labels_np, pred_np, average='binary', zero_division=0)
                    precision = precision_score(labels_np, pred_np, average='binary', zero_division=0)
                    recall = recall_score(labels_np, pred_np, average='binary', zero_division=0)
                except ImportError:
                    f1 = precision = recall = 0.0
                
                return {
                    'accuracy': accuracy,
                    'f1': f1,
                    'precision': precision,
                    'recall': recall,
                    'test_samples': len(test_features)
                }
        
        except Exception as e:
            return {
                'accuracy': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 
                'error': str(e), 'test_samples': 0
            }
    
    def _generate_comprehensive_test_report(self, all_results):
        """生成综合测试报告"""
        self.logger.info("\n" + "="*80)
        self.logger.info("                     综合测试报告")
        self.logger.info("="*80)
        
        # 创建结果目录
        results_dir = "results"
        os.makedirs(results_dir, exist_ok=True)
        
        report_data = []
        
        for algorithm, results in all_results.items():
            self.logger.info(f"\n算法: {algorithm}")
            self.logger.info("-" * 50)
            
            if 'generation' in results:
                gen_results = results['generation']
                
                # 显示每个通道的结果
                for task_name, metrics in gen_results.items():
                    if task_name.endswith('_Average') or task_name == 'Overall_Average':
                        continue
                    
                    self.logger.info(f"\n  任务: {task_name}")
                    self.logger.info(f"    MSE: {metrics.get('MSE', 0):.6f}")
                    self.logger.info(f"    MAE: {metrics.get('MAE', 0):.6f}")
                    self.logger.info(f"    Pearson r: {metrics.get('Pearson_r', 0):.6f}")
                    self.logger.info(f"    DTW: {metrics.get('DTW', 0):.6f}")
                    self.logger.info(f"    Wasserstein: {metrics.get('Wasserstein', 0):.6f}")
                    self.logger.info(f"    推理时间: {metrics.get('Inference_Time_ms', 0):.2f} ms")
                    
                    # 添加到报告数据
                    report_data.append({
                        'Algorithm': algorithm,
                        'Task': task_name,
                        'MSE': metrics.get('MSE', 0),
                        'MAE': metrics.get('MAE', 0),
                        'Pearson_r': metrics.get('Pearson_r', 0),
                        'DTW': metrics.get('DTW', 0),
                        'Wasserstein': metrics.get('Wasserstein', 0),
                        'Inference_Time_ms': metrics.get('Inference_Time_ms', 0)
                    })
                
                # 显示平均结果
                if 'EEG_Average' in gen_results:
                    avg_metrics = gen_results['EEG_Average']
                    self.logger.info(f"\n  EEG平均性能:")
                    self.logger.info(f"    MSE: {avg_metrics.get('MSE', 0):.6f}")
                    self.logger.info(f"    MAE: {avg_metrics.get('MAE', 0):.6f}")
                    self.logger.info(f"    Pearson r: {avg_metrics.get('Pearson_r', 0):.6f}")
                
                if 'Eye_Average' in gen_results:
                    avg_metrics = gen_results['Eye_Average']
                    self.logger.info(f"\n  Eye平均性能:")
                    self.logger.info(f"    MSE: {avg_metrics.get('MSE', 0):.6f}")
                    self.logger.info(f"    MAE: {avg_metrics.get('MAE', 0):.6f}")
                    self.logger.info(f"    Pearson r: {avg_metrics.get('Pearson_r', 0):.6f}")
        
        # 保存详细报告到CSV
        if report_data:
            import pandas as pd
            df = pd.DataFrame(report_data)
            report_path = os.path.join(results_dir, f"comprehensive_test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            df.to_csv(report_path, index=False)
            self.logger.info(f"\n详细测试报告已保存到: {report_path}")
        
        self.logger.info("\n" + "="*80)
        self.logger.info("                   测试完成")
        self.logger.info("="*80)
    
    def load_multi_channel_models(self, checkpoint_dir):
        """加载多通道模型"""
        self.logger.info(f"加载多通道模型从: {checkpoint_dir}")
        
        # 检查实际的文件名格式
        # 首先尝试新格式：EEG_1_generator.pth, Eye_1_generator.pth
        eeg_model_path = os.path.join(checkpoint_dir, "EEG_1_final_generator.pth")
        if not os.path.exists(eeg_model_path):
            eeg_model_path = os.path.join(checkpoint_dir, "EEG_1_generator.pth")
        
        eye_model_path = os.path.join(checkpoint_dir, "Eye_1_final_generator.pth")
        if not os.path.exists(eye_model_path):
            eye_model_path = os.path.join(checkpoint_dir, "Eye_1_generator.pth")
        
        # 加载EEG模型
        if os.path.exists(eeg_model_path):
            checkpoint = torch.load(eeg_model_path, map_location=self.device)
            if hasattr(self.model, 'eeg_generators') and 'alpha_tp9' in self.model.eeg_generators:
                # 尝试不同的键名
                if 'generator' in checkpoint:
                    self.model.eeg_generators['alpha_tp9'].load_state_dict(checkpoint['generator'])
                elif 'model_state_dict' in checkpoint:
                    self.model.eeg_generators['alpha_tp9'].load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.logger.warning(f"EEG检查点中找不到模型权重，可用键: {list(checkpoint.keys())}")
                self.logger.info(f"已加载 EEG 生成器从: {eeg_model_path}")
            elif hasattr(self.model, 'channel_models') and 'EEG_1' in self.model.channel_models:
                # 对于multi_itransformer等模型
                if 'generator' in checkpoint:
                    self.model.channel_models['EEG_1'].load_state_dict(checkpoint['generator'])
                elif 'model_state_dict' in checkpoint:
                    self.model.channel_models['EEG_1'].load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.logger.warning(f"EEG检查点中找不到模型权重，可用键: {list(checkpoint.keys())}")
                self.logger.info(f"已加载 EEG_1 通道模型从: {eeg_model_path}")
            else:
                self.logger.warning(f"模型中找不到 EEG 生成器")
        else:
            self.logger.warning(f"找不到 EEG 生成器检查点: {eeg_model_path}")
        
        # 加载Eye模型
        if os.path.exists(eye_model_path):
            checkpoint = torch.load(eye_model_path, map_location=self.device)
            if hasattr(self.model, 'eye_generators') and 'distance_to_eye_center' in self.model.eye_generators:
                # 尝试不同的键名
                if 'generator' in checkpoint:
                    self.model.eye_generators['distance_to_eye_center'].load_state_dict(checkpoint['generator'])
                elif 'model_state_dict' in checkpoint:
                    self.model.eye_generators['distance_to_eye_center'].load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.logger.warning(f"Eye检查点中找不到模型权重，可用键: {list(checkpoint.keys())}")
                self.logger.info(f"已加载 Eye 生成器从: {eye_model_path}")
            elif hasattr(self.model, 'channel_models') and 'Eye_1' in self.model.channel_models:
                # 对于multi_itransformer等模型
                if 'generator' in checkpoint:
                    self.model.channel_models['Eye_1'].load_state_dict(checkpoint['generator'])
                elif 'model_state_dict' in checkpoint:
                    self.model.channel_models['Eye_1'].load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.logger.warning(f"Eye检查点中找不到模型权重，可用键: {list(checkpoint.keys())}")
                self.logger.info(f"已加载 Eye_1 通道模型从: {eye_model_path}")
            else:
                self.logger.warning(f"模型中找不到 Eye 生成器")
        else:
            self.logger.warning(f"找不到 Eye 生成器检查点: {eye_model_path}")
    
    def load_single_model(self, checkpoint_dir):
        """加载单一模型"""
        self.logger.info(f"加载单一模型从: {checkpoint_dir}")
        
        # 查找生成模型检查点
        for task_name in ['C_to_EEG', 'C_to_Eye']:
            model_path = os.path.join(checkpoint_dir, f"{task_name}_generator.pth")
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.logger.info(f"已加载 {task_name} 模型")
                break
        else:
            # 尝试加载最终模型
            final_path = os.path.join(checkpoint_dir, "generation_final.pth")
            if os.path.exists(final_path):
                checkpoint = torch.load(final_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.logger.info(f"已加载最终生成模型")
            else:
                self.logger.error("找不到任何可加载的模型检查点")
    
    def run_generation_tests(self):
        """运行生成模型测试"""
        self.logger.info("开始测试生成模型...")
        self.model.eval()
        
        test_results = {}
        
        if self.test_loader is None:
            self.logger.warning("测试数据加载器为空，无法进行测试")
            return test_results
        
        with torch.no_grad():
            # 测试多通道模型
            test_results = self.test_multi_channel_model()
        
        return test_results
    
    def load_classification_model(self, checkpoint_dir):
        """加载分类模型"""
        self.logger.info(f"加载分类模型从: {checkpoint_dir}")
        
        # 查找分类模型检查点
        classification_path = os.path.join(checkpoint_dir, "classification_final.pth")
        if os.path.exists(classification_path):
            checkpoint = torch.load(classification_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.logger.info(f"已加载分类模型: {classification_path}")
        else:
            self.logger.warning("找不到分类模型检查点，将使用当前模型状态")
        
        # 设置为分类模式
        if hasattr(self.model, 'set_mode'):
            self.model.set_mode('classification')
    
    def run_classification_tests(self):
        """运行分类模型测试"""
        self.logger.info("开始测试分类模型...")
        self.model.eval()
        classification_results = {}
        test_datasets = self.test_config.get('test_datasets', ['FM', 'OD'])
        if getattr(self, 'test_loader', None) is None:
            self.logger.warning("测试数据加载器为空，无法进行分类测试")
            return classification_results
        with torch.no_grad():
            # 为每个数据集测试分类性能
            for dataset_name in test_datasets:
                self.logger.info(f"测试数据集: {dataset_name}")
                # 测试原始数据分类
                original_metrics = self.test_classification_on_dataset(dataset_name, use_generated=False)
                # 测试增强特征分类（如有需要，可根据实际情况保留或移除）
                enhanced_metrics = self.test_classification_on_dataset(dataset_name, use_generated=True)
                classification_results[dataset_name] = {
                    'original': original_metrics,
                    'enhanced': enhanced_metrics
                }
                self.logger.info(f"{dataset_name} 分类测试完成")
        return classification_results
    
    def test_classification_on_dataset(self, dataset_name, use_generated=False):
        """在特定数据集上测试分类性能"""
        all_predictions = []
        all_labels = []
        total_samples = 0
        correct_predictions = 0
        
        # 根据数据集名称获取对应的数据加载器
        if dataset_name == 'FM':
            # FM数据集用于EEG分类任务
            test_loader = self.get_loader_for_task('C_to_EEG', 'test')
        elif dataset_name == 'OD':
            # OD数据集用于Eye分类任务  
            test_loader = self.get_loader_for_task('C_to_Eye', 'test')
    # ...existing code...
        else:
            self.logger.warning(f"未知的数据集类型: {dataset_name}")
            return {'accuracy': 0.0, 'f1_score': 0.0, 'auc_score': 0.0}
            
        if test_loader is None:
            self.logger.warning(f"无法获取数据集{dataset_name}的测试数据加载器")
            return {'accuracy': 0.0, 'f1_score': 0.0, 'auc_score': 0.0}
        
        for batch in test_loader:
            features, labels, indices_lists, is_real_masks, source_datasets = batch
            
            # 只处理指定数据集的样本
            dataset_mask = [ds == dataset_name for ds in source_datasets]
            if not any(dataset_mask):
                continue
            
            # 过滤出当前数据集的样本
            batch_features = []
            batch_labels = []
            
            for i, is_target_dataset in enumerate(dataset_mask):
                if is_target_dataset:
                    sample_features = features[i:i+1].to(self.device)
                    sample_labels = labels[i:i+1].to(self.device)
                    if use_generated:
                        enhanced_features = self.enhance_features_for_classification(sample_features, [dataset_name])
                        sample_features = enhanced_features
                    batch_features.append(sample_features)
                    batch_labels.append(sample_labels)
            
            if not batch_features:
                continue
            
            # 拼接批次数据
            batch_features = torch.cat(batch_features, dim=0)
            batch_labels = torch.cat(batch_labels, dim=0)
            
            # 使用完整特征进行分类（包括生成的特征）
            # batch_features已经是增强后的完整特征 [batch, seq_len, total_features]
            
            # 分类预测
            try:
                cls_outputs = self.model(batch_features)
                if isinstance(cls_outputs, dict) and 'classification' in cls_outputs:
                    predictions = cls_outputs['classification']
                else:
                    predictions = cls_outputs
                
                # 计算准确率
                _, predicted_classes = torch.max(predictions, 1)
                correct_predictions += (predicted_classes == batch_labels).sum().item()
                total_samples += batch_labels.size(0)
                
                # 收集预测结果用于其他指标计算
                all_predictions.extend(predicted_classes.cpu().numpy())
                all_labels.extend(batch_labels.cpu().numpy())
                
            except Exception as e:
                self.logger.warning(f"分类预测时出错: {e}")
                continue
        
        # 计算分类指标
        if total_samples > 0:
            accuracy = correct_predictions / total_samples
            
            # 计算其他分类指标
            try:
                from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
                
                f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
                precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
                recall = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
                
                # 生成分类报告
                report = classification_report(all_labels, all_predictions, zero_division=0, output_dict=True)
                
                metrics = {
                    'accuracy': accuracy,
                    'f1_score': f1,
                    'precision': precision,
                    'recall': recall,
                    'total_samples': total_samples,
                    'classification_report': report
                }
                
                self.logger.info(f"  准确率: {accuracy:.4f}")
                self.logger.info(f"  F1分数: {f1:.4f}")
                self.logger.info(f"  精确率: {precision:.4f}")
                self.logger.info(f"  召回率: {recall:.4f}")
                self.logger.info(f"  测试样本数: {total_samples}")
                
                return metrics
                
            except ImportError as e:
                self.logger.warning(f"无法导入sklearn指标: {e}")
                return {
                    'accuracy': accuracy,
                    'total_samples': total_samples
                }
        else:
            self.logger.warning(f"没有找到 {dataset_name} 数据集的有效样本")
            return {
                'accuracy': 0.0,
                'total_samples': 0
            }
    
    def test_multi_channel_model(self):
        """测试多通道模型"""
        test_results = {}
        
        # 测试EEG通道
        self.logger.info(f"测试 EEG_1 (alpha_tp9)...")
        eeg_metrics = self.evaluate_channel_performance('EEG_1')
        test_results['C_to_alpha_tp9'] = eeg_metrics
        
        self.logger.info(f"EEG_1 测试结果:")
        self.logger.info(f"  MSE: {eeg_metrics['MSE']:.6f}")
        self.logger.info(f"  MAE: {eeg_metrics['MAE']:.6f}")
        self.logger.info(f"  Pearson r: {eeg_metrics['Pearson_r']:.6f}")
        
        # 测试Eye通道
        self.logger.info(f"测试 Eye_1 (distance_to_eye_center)...")
        eye_metrics = self.evaluate_channel_performance('Eye_1')
        test_results['C_to_distance_to_eye_center'] = eye_metrics
        
        self.logger.info(f"Eye_1 测试结果:")
        self.logger.info(f"  MSE: {eye_metrics['MSE']:.6f}")
        self.logger.info(f"  MAE: {eye_metrics['MAE']:.6f}")
        self.logger.info(f"  Pearson r: {eye_metrics['Pearson_r']:.6f}")
        
        # 计算平均指标
        test_results['EEG_Average'] = eeg_metrics
        test_results['Eye_Average'] = eye_metrics
        test_results['Overall_Average'] = self.calculate_weighted_average_metrics(
            eeg_metrics, eye_metrics, 1, 1  # 每种类型只有1个通道
        )
        
        return test_results
    
    def test_single_model(self):
        """测试单一模型"""
        test_results = {}
        
        for task_name in ['C_to_EEG', 'C_to_Eye']:
            self.logger.info(f"测试 {task_name}...")
            
            metrics = self.evaluate_channel_performance(task_name)
            test_results[task_name] = metrics
            
            self.logger.info(f"{task_name} 测试结果:")
            self.logger.info(f"  MSE: {metrics['MSE']:.6f}")
            self.logger.info(f"  MAE: {metrics['MAE']:.6f}")
            self.logger.info(f"  Pearson r: {metrics['Pearson_r']:.6f}")
        
        return test_results
    
    def evaluate_channel_performance(self, channel_name):
        """评估单个通道的性能"""
        all_generated = []
        all_targets = []
        sample_count = 0
        max_samples = 200  # 限制测试样本数量
        
        # 根据通道名确定使用哪个数据集
        if channel_name == 'EEG_1':
            # EEG通道用FM数据集测试
            test_loader = self.test_loaders.get('FM')
            target_feature_idx = 7  # alpha_tp9在FM数据中的索引
            target_dataset = 'FM'
        elif channel_name == 'Eye_1':
            # Eye通道用OD数据集测试  
            test_loader = self.test_loaders.get('OD')
            target_feature_idx = 0  # distance_to_eye_center在OD数据中的索引（第一个特征）
            target_dataset = 'OD'
        else:
            self.logger.warning(f"未知的通道名: {channel_name}")
            return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0, 'Inference_Time_ms': 0.0}
        
        if test_loader is None:
            self.logger.warning(f"无法获取{target_dataset}的测试数据加载器")
            return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0, 'Inference_Time_ms': 0.0}
        
        self.model.eval()
        with torch.no_grad():
            for batch in test_loader:
                if sample_count >= max_samples:
                    break
                    
                # 处理批次数据
                if isinstance(batch, (list, tuple)) and len(batch) >= 5:
                    features, labels, indices_lists, is_real_masks, source_datasets = batch
                else:
                    # 如果批次格式不同，尝试简化处理
                    features = batch[0] if isinstance(batch, (list, tuple)) else batch
                    source_datasets = [target_dataset] * features.shape[0]
                
                features = features.to(self.device)  # [B, T, F]
                
                for i in range(features.shape[0]):
                    if sample_count >= max_samples:
                        break
                        
                    sample_features = features[i:i+1]  # [1, T, F]
                    
                    # 提取公共特征（前7个特征）
                    common_features = sample_features[:, :, :7]  # [1, T, 7]
                    
                    # 提取目标特征
                    if target_dataset == 'FM':
                        # FM数据集，目标是alpha_tp9（第8个特征，索引7）
                        target = sample_features[:, :, 7:8]  # [1, T, 1]
                    else:
                        # OD数据集，目标是distance_to_eye_center（第1个特征，索引0）
                        target = sample_features[:, :, 0:1]  # [1, T, 1]
                    
                    try:
                        # 使用模型生成数据
                        if hasattr(self.model, 'channel_models') and channel_name in self.model.channel_models:
                            # 对于multi_itransformer等模型
                            generated = self.model(common_features, channel_name)
                        elif hasattr(self.model, 'generate_channel'):
                            generated = self.model.generate_channel(common_features, channel_name)
                        else:
                            self.logger.warning(f"模型不支持通道 {channel_name}")
                            continue
                        
                        # 确保生成数据的形状正确
                        if generated is not None and isinstance(generated, torch.Tensor):
                            # 生成数据应该是 [1, T, 1] 格式
                            if len(generated.shape) == 3 and generated.shape[2] == 1:
                                all_generated.append(generated.detach())
                                all_targets.append(target.detach())
                                sample_count += 1
                                
                                self.logger.debug(f"样本 {sample_count}: 生成形状 {generated.shape}, 目标形状 {target.shape}")
                            else:
                                self.logger.warning(f"生成数据形状不正确: {generated.shape}")
                        
                    except Exception as e:
                        self.logger.warning(f"生成数据时出错 {channel_name}: {e}")
                        continue
        
        if not all_generated:
            self.logger.warning(f"没有成功生成任何数据用于 {channel_name}")
            return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0, 'Inference_Time_ms': 0.0}
        
        # 拼接所有生成的数据
        generated_tensor = torch.cat(all_generated, dim=0)  # [N, T, 1]
        target_tensor = torch.cat(all_targets, dim=0)      # [N, T, 1]
        
        self.logger.info(f"最终拼接形状: 生成 {generated_tensor.shape}, 目标 {target_tensor.shape}")
        
        # 计算评估指标
        task_name = f"C_to_{channel_name.split('_')[0].lower()}_feature"  # 用于指标计算的任务名
        metrics = self.calculate_generation_metrics(generated_tensor, target_tensor, task_name)
        
        return metrics
    
    def calculate_average_metrics(self, metrics_list):
        """计算多个指标的平均值"""
        if not metrics_list:
            return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0, 'Inference_Time_ms': 0.0}
        
        avg_metrics = {}
        for key in ['MSE', 'MAE', 'Pearson_r', 'DTW', 'Wasserstein', 'Inference_Time_ms']:
            values = [m.get(key, 0.0) for m in metrics_list]
            avg_metrics[key] = np.mean(values) if values else 0.0
        
        return avg_metrics
    
    def calculate_weighted_average_metrics(self, eeg_metrics, eye_metrics, eeg_weight, eye_weight):
        """计算加权平均指标"""
        total_weight = eeg_weight + eye_weight
        weighted_metrics = {}
        
        for key in ['MSE', 'MAE', 'Pearson_r', 'DTW', 'Wasserstein', 'Inference_Time_ms']:
            eeg_val = eeg_metrics.get(key, 0.0)
            eye_val = eye_metrics.get(key, 0.0)
            weighted_metrics[key] = (eeg_val * eeg_weight + eye_val * eye_weight) / total_weight
        
        return weighted_metrics
    

    def train_generation_epoch(self, task_name: str, epoch: int = 0) -> Tuple[float, Dict[str, float]]:
        """训练一个生成epoch - 多通道模式"""
        self.model.train()
        total_loss = 0.0
        batch_count = 0
        
        # 用于累积指标计算
        all_generated = []
        all_targets = []
        valid_samples_count = 0
        max_samples_for_metrics = 500
        
        # 根据任务获取对应的训练数据加载器
        train_loader = self.get_loader_for_task(task_name, 'train')
        if train_loader is None:
            self.logger.warning(f"无法获取任务{task_name}的训练数据加载器")
            return 0.0, {}
        
        # 显示数据加载信息
        total_samples = len(train_loader.dataset) if hasattr(train_loader, 'dataset') else 0
        total_batches = len(train_loader)
        self.logger.info(f"开始训练任务 {task_name} Epoch {epoch}: 总样本数 {total_samples}, 总批次数 {total_batches}")
        
        import time
        start_time = time.time()
        
        for batch_idx, batch in enumerate(train_loader):
            features, labels, indices_lists, is_real_masks, source_datasets = batch
            # 数据加载器输出: [batch, channels, seq_len] -> 需要转换为 [batch, seq_len, channels]
            if features.dim() == 3 and features.shape[1] == 15 and features.shape[2] == 320:
                # 确认是 [batch, 15, 320] 格式，转换为 [batch, 320, 15]
                features = features.transpose(1, 2)  
            features = features.to(self.device)  # [batch, seq_len, channels]
            
            self.optimizer.zero_grad()
            batch_loss = 0.0
            batch_sample_count = 0  # 当前批次实际处理的样本数
            
            # 检查是否为多通道模式（RGAN或TimeMixer）
            if hasattr(self.model, 'eeg_generators') or hasattr(self.model, 'channel_models'):
                # 多通道模式：分别训练每个通道
                batch_loss, batch_sample_count = self.train_multi_channel_batch(
                    features, source_datasets, task_name, 
                    all_generated, all_targets, max_samples_for_metrics
                )
            else:
                # 原有的单模型模式
                batch_loss, batch_sample_count = self.train_single_model_batch(
                    features, source_datasets, task_name,
                    all_generated, all_targets, max_samples_for_metrics
                )
            
            if isinstance(batch_loss, torch.Tensor) and batch_loss.item() > 0:
                batch_loss.backward()
                self.optimizer.step()
                
                total_loss += batch_loss.item()
                batch_count += 1
                valid_samples_count += batch_sample_count  # 累加实际处理的样本数
            
            # 只保留每100个批次额外记录到日志
            if batch_idx % 100 == 0:
                current_time = time.time()
                elapsed_time = current_time - start_time
                progress_pct = (batch_idx + 1) / total_batches * 100
                batches_per_second = (batch_idx + 1) / elapsed_time if elapsed_time > 0 else 0
                current_loss = batch_loss.item() if isinstance(batch_loss, torch.Tensor) else 0
                avg_loss_so_far = total_loss / max(batch_count, 1)
                self.logger.info(f'生成训练进度 - 批次 {batch_idx+1}/{total_batches} ({progress_pct:.1f}%) | '
                                f'损失: {current_loss:.6f} | 处理样本: {batch_sample_count} | '
                                f'速度: {batches_per_second:.1f}批次/s')
        
        # ...existing code...
        
        avg_loss = total_loss / max(batch_count, 1)
        
        # 计算生成指标 (根据配置的评估间隔)
        metrics = {}
        self.logger.info(f"任务 {task_name}: 处理了 {valid_samples_count} 个有效样本")
        
        # 检查训练时评估配置
        eval_cfg = self.config.get('evaluation', {}) if hasattr(self, 'config') else {}
        training_eval_cfg = eval_cfg.get('training_evaluation', {})
        training_eval_enabled = training_eval_cfg.get('enabled', False)
        
        # 只在最后一个epoch或者训练评估启用时才进行评估
        is_final_epoch = (epoch == self.generation_epochs - 1)
        should_evaluate = is_final_epoch or training_eval_enabled
        
        if should_evaluate and all_generated and all_targets:
            # 调试数据形状
            self._debug_data_shapes(all_generated, all_targets, task_name)
            
            try:
                generated_concat = torch.cat(all_generated, dim=0)
                targets_concat = torch.cat(all_targets, dim=0)
                self.logger.info(f"拼接后形状: 生成 {generated_concat.shape}, 目标 {targets_concat.shape}")
                metrics = self.calculate_generation_metrics(generated_concat, targets_concat, task_name)
                self.logger.info(f"Epoch {epoch}: 完成评估 (最终epoch评估)")
            except Exception as e:
                self.logger.warning(f"计算生成指标时出错: {str(e)}")
                metrics = self.calculate_epoch_metrics_fallback(task_name)
        elif not should_evaluate:
            self.logger.debug(f"Epoch {epoch}: 跳过评估 (训练时禁用详细评估)")
            # 只计算基本的损失指标，不做复杂评估
            metrics = {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0, 'Inference_Time_ms': 0.0}
        else:
            metrics = self.calculate_epoch_metrics_fallback(task_name)
        
        # 记录TensorBoard指标
        if self.tb_writer is not None:
            # 记录训练损失
            self.log_metrics_to_tensorboard({'Loss': avg_loss}, epoch, 'Generation_Train', task_name)
            
            # 记录生成指标
            if metrics:
                self.log_metrics_to_tensorboard(metrics, epoch, 'Generation_Metrics', task_name)
            
            # 记录学习率
            self.log_learning_rate_to_tensorboard(epoch)
            
            # 每10个epoch记录一次模型参数
            if epoch % 10 == 0:
                self.log_model_parameters_to_tensorboard(epoch)
            
            # 每20个epoch记录一次时间序列可视化
            if epoch % 20 == 0 and all_generated and all_targets:
                try:
                    # 选择前几个样本进行可视化
                    num_vis_samples = min(3, len(all_generated))
                    if num_vis_samples > 0:
                        vis_generated = torch.cat(all_generated[:num_vis_samples], dim=0)
                        vis_targets = torch.cat(all_targets[:num_vis_samples], dim=0)
                        self.log_time_series_to_tensorboard(
                            vis_targets, vis_generated, epoch, f'TimeSeries/{task_name}', num_vis_samples
                        )
                except Exception as e:
                    self.logger.warning(f"记录时间序列可视化时出错: {e}")
        
        return avg_loss, metrics
    
    def train_multi_channel_batch(self, features, source_datasets, task_name, all_generated, all_targets, max_samples):
        """多通道模式的批次训练"""
        batch_loss = 0.0
        processed_samples = 0
        
        # 根据任务名确定是训练哪个通道和目标数据集
        feature_name = task_name.replace('C_to_', '')
        
        # 使用统一的特征映射
        if feature_name in EEG_FEATURES:
            target_dataset = 'FM'
            channel_idx = EEG_FEATURES.index(feature_name)
            target_channel_start = 7 + channel_idx  # EEG通道从索引7开始
        elif feature_name in EYE_FEATURES:
            target_dataset = 'OD'
            channel_idx = EYE_FEATURES.index(feature_name)
            target_channel_start = self.feature_names.index(feature_name)
  # Eye通道从索引12开始
        elif task_name.startswith('C_to_EEG_'):
            channel_idx = int(task_name.split('_')[-1]) - 1 
            target_dataset = 'FM'
            target_channel_start = 7 + channel_idx  # EEG通道从索引7开始
        elif task_name.startswith('C_to_Eye_'):
            channel_idx = int(task_name.split('_')[-1]) - 1 
            target_dataset = 'OD'
            target_channel_start = self.feature_names.index(feature_name)
  # Eye通道从索引12开始
        else:
            self.logger.warning(f"未知任务类型: {task_name}，使用默认FM数据集")
            target_dataset = 'FM'
            target_channel_start = 7  # 默认使用第一个EEG通道
        
        # 处理批次中的每个样本
        for i, dataset_name in enumerate(source_datasets):
            if dataset_name != target_dataset:
                continue
            
            processed_samples += 1
            # features输入应该已经是 [1, seq_len, channels] 格式
            sample_features = features[i:i+1]  # [1, seq_len, channels]
            
            # 再次验证数据形状 - 确保是正确的 [1, 320, 15] 格式
                
            # 提取公共特征C作为输入
            common_indices = self.get_common_indices()
            common_features = sample_features[:, :, common_indices]  # [1, seq_len, 7]
            
            # 提取目标通道的数据  
            if target_channel_start >= sample_features.shape[2]:
                self.logger.error(f"索引超出范围: target_channel_start={target_channel_start}, 但特征维度只有{sample_features.shape[2]}")
                continue
                
            target_channel = sample_features[:, :, target_channel_start:target_channel_start+1]  # [1, seq_len, 1]
            
            # 生成单通道特征 - 保持 [B, T, F] 格式
            if hasattr(self.model, 'get_generation_output'):
                generated = self.model.get_generation_output(common_features, task_name)
            else:
                # 对于没有get_generation_output方法的模型，使用直接调用
                # 需要将task_name转换为channel_name
                channel_name = self._get_channel_name_from_task(task_name)
                generated = self.model(common_features, channel_name)
            
            if generated is not None:
                # 确保生成的数据格式正确 [batch, time_steps, 1]
                if len(generated.shape) == 3:
                    # 如果是 [batch, time_steps, channels] 且 channels > 1，只取第一个通道
                    if generated.shape[2] > 1:
                        generated = generated[:, :, 0:1]  # [batch, time_steps, 1]
                elif len(generated.shape) == 2:
                    generated = generated.unsqueeze(2)  # [batch, time_steps, 1]
                
                # target_channel已经是正确的格式 [batch, time_steps, 1]
                
                loss = self.mse_criterion(generated, target_channel)
                batch_loss += loss
                
                # 收集用于指标计算的数据 - 确保形状一致
                if len(all_generated) < max_samples:
                    all_generated.append(generated.detach())  # [1, time_steps, 1]
                    all_targets.append(target_channel.detach())  # [1, time_steps, 1]
        
        return batch_loss, processed_samples
    
    def train_single_model_batch(self, features, source_datasets, task_name, all_generated, all_targets, max_samples):
        """原有单模型模式的批次训练"""
        batch_loss = 0.0
        processed_samples = 0
        
        for i, dataset_name in enumerate(source_datasets):
            # 根据任务名确定是否需要处理此样本
            feature_name = task_name.replace('C_to_', '')
            
            if feature_name in EEG_FEATURES and dataset_name != 'FM':
                continue
            elif feature_name in EYE_FEATURES and dataset_name != 'OD':
                continue
            elif task_name == 'C_to_EEG' and dataset_name != 'FM':
                continue
            elif task_name == 'C_to_Eye' and dataset_name != 'OD':
                continue
            
            processed_samples += 1
            sample_features = features[i:i+1]  # [1, channels, seq_len]
            
            # 提取公共特征C作为输入
            common_indices = self.get_common_indices()
            common_features = sample_features[:, common_indices, :]  # [1, 7, seq_len]
            
            # 根据任务确定目标特征
            if feature_name in EEG_FEATURES or task_name == 'C_to_EEG':
                eeg_indices = self.get_eeg_indices()
                target_features = sample_features[:, eeg_indices, :]  # [1, 5, seq_len]
            elif feature_name in EYE_FEATURES or task_name == 'C_to_Eye':
                eye_indices = self.get_eye_indices()
                target_features = sample_features[:, :, eye_indices]  # [1, T, 3]
            else:
                continue
            
            # 生成特征 - 保持 [B, T, F] 格式
            gen_outputs = self.model(common_features, task_name)
            
            # 从字典中提取生成的特征
            if isinstance(gen_outputs, dict) and 'generated' in gen_outputs:
                generated = gen_outputs['generated']  # [batch, time_steps, channels]
            elif isinstance(gen_outputs, torch.Tensor):
                generated = gen_outputs  # [batch, time_steps, channels]
            else:
                continue
            
            # target_features已经是正确格式 [batch, time_steps, channels]
            
            loss = self.mse_criterion(generated, target_features)
            batch_loss += loss
            
            # 收集用于指标计算的数据 - 确保形状一致
            if len(all_generated) < max_samples:
                all_generated.append(generated.detach())  # [1, seq_len, channels]
                all_targets.append(target_features.detach())  # [1, seq_len, channels]
        
        return batch_loss, processed_samples
    
    def validate_generation_epoch(self, task_name: str) -> float:
        """验证生成模型 - 多通道模式"""
        self.model.eval()
        total_loss = 0.0
        batch_count = 0
        
        # 每个任务用对应的验证集
        val_loader = self.get_loader_for_task(task_name, 'val')
        # 调试输出val_loader信息
        if val_loader is None:
            self.logger.warning(f"验证集加载器为 None: task_name={task_name}")
            return {'mse': 0.0, 'dtw': 0.0, 'wasserstein': 0.0}
        else:
            try:
                dataset_len = len(val_loader.dataset) if hasattr(val_loader, 'dataset') else '无dataset属性'
                batch_len = len(val_loader)
                self.logger.info(f"验证集加载器信息: task_name={task_name}, dataset_len={dataset_len}, batch_len={batch_len}")
            except Exception as e:
                self.logger.warning(f"无法获取验证集长度信息: {e}")
        total_mse, total_dtw, total_wasser, batch_count = 0.0, 0.0, 0.0, 0
        self.logger.info(f"开始验证任务 {task_name}，准备处理验证批次...")
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                features, labels, indices_lists, is_real_masks, source_datasets = batch
                features = features.to(self.device)
                
                # 强制使用多通道模式，移除兼容性检查
                metrics = self.validate_multi_channel_batch(features, source_datasets, task_name)
                total_mse += metrics.get('mse', 0.0)
                total_dtw += metrics.get('dtw', 0.0)
                total_wasser += metrics.get('wasserstein', 0.0)
                batch_count += 1
                
                if batch_idx % 10 == 0:  # 每10个批次输出一次进度
                    self.logger.info(f"验证进度: 批次 {batch_idx+1}/{len(val_loader)}, 当前MSE: {metrics.get('mse', 0.0):.6f}")
        if batch_count == 0:
            self.logger.warning(f"验证任务 {task_name} 未处理任何有效批次！")
            return {'mse': 0.0, 'dtw': 0.0, 'wasserstein': 0.0}
        
        final_metrics = {
            'mse': total_mse / batch_count,
            'dtw': total_dtw / batch_count,
            'wasserstein': total_wasser / batch_count
        }
        self.logger.info(f"验证任务 {task_name} 完成: 处理了 {batch_count} 个批次, MSE={final_metrics['mse']:.6f}, DTW={final_metrics['dtw']:.6f}, Wasserstein={final_metrics['wasserstein']:.6f}")
        return final_metrics
    
    def validate_multi_channel_batch(self, features, source_datasets, task_name):
        """多通道模式的批次验证"""
        batch_loss = 0.0
        dtw_total = 0.0
        wasserstein_total = 0.0
        count = 0
        from scipy.spatial.distance import euclidean
        from scipy.stats import wasserstein_distance
        
        # 简化DTW计算函数
        def simple_dtw(x, y):
            """简化的DTW计算"""
            n, m = len(x), len(y)
            dtw_matrix = np.full((n + 1, m + 1), np.inf)
            dtw_matrix[0, 0] = 0
            
            for i in range(1, n + 1):
                for j in range(1, m + 1):
                    cost = euclidean([x[i-1]], [y[j-1]])
                    dtw_matrix[i, j] = cost + min(dtw_matrix[i-1, j],
                                                 dtw_matrix[i, j-1],
                                                 dtw_matrix[i-1, j-1])
            return dtw_matrix[n, m]

        feature_name = task_name.replace('C_to_', '')
        
        if feature_name in EEG_FEATURES:
            channel_idx = EEG_FEATURES.index(feature_name)
            target_dataset = 'FM'
            target_channel_start = 7 + channel_idx
        elif feature_name in EYE_FEATURES:
            channel_idx = EYE_FEATURES.index(feature_name)
            target_dataset = 'OD'
            target_channel_start = self.feature_names.index(feature_name)

        elif task_name.startswith('C_to_EEG_'):
            channel_idx = int(task_name.split('_')[-1]) - 1
            target_dataset = 'FM'
            target_channel_start = 7 + channel_idx
        elif task_name.startswith('C_to_Eye_'):
            channel_idx = int(task_name.split('_')[-1]) - 1
            target_dataset = 'OD'
            target_channel_start = self.feature_names.index(feature_name)

        else:
            self.logger.warning(f"未知任务类型: {task_name}")
            return {'mse': 0.0, 'dtw': 0.0, 'wasserstein': 0.0}

        for i, dataset_name in enumerate(source_datasets):
            if dataset_name != target_dataset:
                continue
            
            sample_features = features[i:i+1]
            common_indices = self.get_common_indices()
            common_features = sample_features[:, :, common_indices]
            target_channel = sample_features[:, :, target_channel_start:target_channel_start+1]
            
            if hasattr(self.model, 'get_generation_output'):
                generated = self.model.get_generation_output(common_features, task_name)
            else:
                generated = self.model(common_features, task_name)
            
            if generated is not None:
                # [1, T, 1] -> [T]
                gen_np = generated.detach().cpu().numpy().reshape(-1)
                tgt_np = target_channel.detach().cpu().numpy().reshape(-1)
                # MSE
                mse = np.mean((gen_np - tgt_np) ** 2)
                batch_loss += mse
                # DTW 计算
                try:
                    dtw_dist = simple_dtw(gen_np, tgt_np)
                except Exception:
                    dtw_dist = np.sqrt(np.sum((gen_np - tgt_np) ** 2))  # 欧几里得距离作为替代
                dtw_total += dtw_dist if dtw_dist is not None and not np.isnan(dtw_dist) else 0.0
                # Wasserstein
                wasser = wasserstein_distance(gen_np, tgt_np)
                wasserstein_total += wasser
                count += 1
        if count == 0:
            return {'mse': 0.0, 'dtw': 0.0, 'wasserstein': 0.0}
        return {
            'mse': batch_loss / count,
            'dtw': dtw_total / count,
            'wasserstein': wasserstein_total / count
        }
    
    def validate_single_model_batch(self, features, source_datasets, task_name):
        """原有单模型模式的批次验证"""
        batch_loss = 0.0
        
        for i, dataset_name in enumerate(source_datasets):
            if task_name == 'C_to_EEG' and dataset_name != 'FM':
                continue
            elif task_name == 'C_to_Eye' and dataset_name != 'OD':
                continue
            # ...existing code...
                continue
            
            sample_features = features[i:i+1]
            common_indices = self.get_common_indices()
            common_features = sample_features[:, common_indices, :]
            
            if task_name == 'C_to_EEG':
                eeg_indices = self.get_eeg_indices()
                target_features = sample_features[:, :, eeg_indices]  # [1, T, n_eeg]
            elif task_name == 'C_to_Eye':
                eye_indices = self.get_eye_indices()
                target_features = sample_features[:, :, eye_indices]  # [1, T, n_eye]
            else:
                continue
            
            gen_outputs = self.model(common_features, task_name)
            
            if isinstance(gen_outputs, dict) and 'generated' in gen_outputs:
                generated = gen_outputs['generated']  # 保持 [B, T, F] 格式
            elif isinstance(gen_outputs, torch.Tensor):
                generated = gen_outputs  # 保持 [B, T, F] 格式
            else:
                continue
            
            loss = self.mse_criterion(generated, target_features)
            batch_loss += loss
        
        return batch_loss
    
    def train_classification_phase(self):
        """阶段2：训练分类模型"""
        self.logger.info("="*50)
        self.logger.info("开始阶段2：训练分类模型")
        self.logger.info("="*50)
        
        # 加载最佳生成模型
        generation_path = f"checkpoints/{self.algorithm}/generation_final.pth"
        if os.path.exists(generation_path):
            load_checkpoint(self.model, self.optimizer, generation_path)
            self.logger.info(f"加载生成模型: {generation_path}")
        
        self.model.set_mode('classification')
        
        # 分类阶段使用早停获得最佳性能
        classification_early_stopping = EarlyStopping(patience=15, min_delta=0.001, restore_best_weights=False)
        
        best_val_loss = float('inf')
        best_epoch = -1
        for epoch in range(self.classification_epochs):
            self.logger.info(f"分类阶段 Epoch {epoch}/{self.classification_epochs}")
            # 训练+验证每个batch
            total_loss = 0.0
            total_correct = 0
            total_samples = 0
            start_time = time.time()
            total_batches = len(self.train_loader) if self.train_loader is not None else 0
            self.logger.info(f"开始分类训练 Epoch {epoch}: 总批次数 {total_batches}")
            for batch_idx, batch in enumerate(self.train_loader):
                features, labels, indices_lists, is_real_masks, source_datasets = batch
                features = features.to(self.device)
                labels = labels.to(self.device)
                self.optimizer.zero_grad()
                enhanced_features = self.enhance_features_for_classification(features, source_datasets)
                cls_outputs = self.model(enhanced_features)
                if 'classification' in cls_outputs:
                    cls_loss = self.cls_criterion(cls_outputs['classification'], labels)
                    cls_loss.backward()
                    for param in self.model.parameters():
                        if param.grad is not None:
                            pass  # ...existing code...
                    self.optimizer.step()
                    total_loss += cls_loss.item()
                    _, predicted = torch.max(cls_outputs['classification'].data, 1)
                    total_correct += (predicted == labels).sum().item()
                    total_samples += labels.size(0)
                
                # 实时进度显示（可选）
                if batch_idx % 10 == 0 or batch_idx == total_batches - 1:
                    current_time = time.time()
                    elapsed_time = current_time - start_time
                    progress_pct = (batch_idx + 1) / total_batches * 100
                    batches_per_second = (batch_idx + 1) / elapsed_time if elapsed_time > 0 else 0
                    remaining_batches = total_batches - (batch_idx + 1)
                    eta_seconds = remaining_batches / batches_per_second if batches_per_second > 0 else 0
                    progress_bar_length = 30
                    filled_length = int(progress_bar_length * progress_pct / 100)
                    bar = '█' * filled_length + '░' * (progress_bar_length - filled_length)
                    def format_time(seconds):
                        m, s = divmod(int(seconds), 60)
                        h, m = divmod(m, 60)
                        return f"{h:d}:{m:02d}:{s:02d}"
                    current_loss = cls_loss.item() if 'classification' in cls_outputs else 0
                    current_acc = total_correct / max(total_samples, 1)
                    avg_loss_so_far = total_loss / max(batch_idx + 1, 1)
                    print(f"\r分类训练 Epoch {epoch} [{bar}] {progress_pct:5.1f}% "
                          f"({batch_idx+1}/{total_batches}) | "
                          f"Loss: {current_loss:.4f} (平均: {avg_loss_so_far:.4f}) | "
                          f"Acc: {current_acc:.4f} ({total_correct}/{total_samples}) | "
                          f"速度: {batches_per_second:.1f}批次/s | "
                          f"剩余: {format_time(eta_seconds)}", end='', flush=True)
            print()
            avg_loss = total_loss / max(total_batches, 1)
            avg_acc = total_correct / max(total_samples, 1)
            self.logger.info(f"Epoch {epoch}: Train Loss: {avg_loss:.6f}, Train Acc: {avg_acc:.4f}")
            
            # 每个epoch结束后进行验证并保存最佳模型
            val_loss, val_acc = self.validate_classification_epoch(epoch)
            self.logger.info(f"Epoch {epoch}: Val Loss: {val_loss:.6f}, Val Acc: {val_acc:.4f}")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                os.makedirs(f"checkpoints/{self.algorithm}", exist_ok=True)
                best_path = f"checkpoints/{self.algorithm}/classification_best.pth"
                save_checkpoint(self.model, self.optimizer, epoch, val_loss, best_path)
                self.logger.info(f"保存当前最佳模型到: {best_path} (Val Loss: {val_loss:.6f}) [epoch {epoch}]")
            
            # 早停检查
            if classification_early_stopping(val_loss, None):
                self.logger.info(f"分类阶段早停于 epoch {epoch}")
                break
            
            # 每2个epoch保存一次检查点    
            if epoch % 2 == 0:
                os.makedirs(f"checkpoints/{self.algorithm}", exist_ok=True)
                checkpoint_path = f"checkpoints/{self.algorithm}/classification_epoch_{epoch}.pth"
                save_checkpoint(self.model, self.optimizer, epoch, avg_loss, checkpoint_path)
        
        # 保存最终模型
        os.makedirs(f"checkpoints/{self.algorithm}", exist_ok=True)
        final_path = f"checkpoints/{self.algorithm}/classification_final.pth"
        save_checkpoint(self.model, self.optimizer, self.classification_epochs, avg_loss, final_path)
        self.logger.info(f"分类模型训练完成，保存至: {final_path}")
    
    def train_classification_epoch(self, epoch: int = 0) -> Tuple[float, float]:
        """训练一个分类epoch"""
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        import time
        start_time = time.time()
        
        total_batches = len(self.train_loader) if self.train_loader is not None else 0
        self.logger.info(f"开始分类训练 Epoch {epoch}: 总批次数 {total_batches}")
        
        for batch_idx, batch in enumerate(self.train_loader):
            features, labels, indices_lists, is_real_masks, source_datasets = batch
            features = features.to(self.device)  # [batch, seq_len, channels]
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # ...existing code...
            enhanced_features = self.enhance_features_for_classification(features, source_datasets)
            
            # 使用完整特征进行分类（包括生成的特征）
            # enhanced_features包含所有特征 [batch, seq_len, total_features]
            
            # 分类
            cls_outputs = self.model(enhanced_features)
            
            if 'classification' in cls_outputs:
                cls_loss = self.cls_criterion(cls_outputs['classification'], labels)
                cls_loss.backward()
                # 梯度裁剪 - 使用手动方式
                for param in self.model.parameters():
                    if param.grad is not None:
                        param.grad.data.clamp_(-1.0, 1.0)
                self.optimizer.step()
                
                total_loss += cls_loss.item()
                
                # 计算准确率
                _, predicted = torch.max(cls_outputs['classification'].data, 1)
                total_correct += (predicted == labels).sum().item()
                total_samples += labels.size(0)
                
                # 更好的实时进度显示
                if batch_idx % 10 == 0 or batch_idx == total_batches - 1:
                    current_time = time.time()
                    elapsed_time = current_time - start_time
                    
                    # 计算进度百分比
                    progress_pct = (batch_idx + 1) / total_batches * 100
                    
                    # 计算速度和预估剩余时间
                    batches_per_second = (batch_idx + 1) / elapsed_time if elapsed_time > 0 else 0
                    remaining_batches = total_batches - (batch_idx + 1)
                    eta_seconds = remaining_batches / batches_per_second if batches_per_second > 0 else 0
                    
                    # 进度条
                    progress_bar_length = 30
                    filled_length = int(progress_bar_length * progress_pct / 100)
                    bar = '█' * filled_length + '░' * (progress_bar_length - filled_length)
                    
                    # 格式化时间
                    def format_time(seconds):
                        if seconds < 60:
                            return f"{int(seconds)}s"
                        elif seconds < 3600:
                            return f"{int(seconds//60)}m{int(seconds%60)}s"
                        else:
                            return f"{int(seconds//3600)}h{int((seconds%3600)//60)}m"
                    
                    # 当前批次指标
                    current_loss = cls_loss.item()
                    current_acc = total_correct / max(total_samples, 1)
                    avg_loss_so_far = total_loss / max(batch_idx + 1, 1)
                    
                    # 实时显示
                    print(f"\r分类训练 Epoch {epoch} [{bar}] {progress_pct:5.1f}% "
                          f"({batch_idx+1}/{total_batches}) | "
                          f"Loss: {current_loss:.4f} (平均: {avg_loss_so_far:.4f}) | "
                          f"Acc: {current_acc:.4f} ({total_correct}/{total_samples}) | "
                          f"速度: {batches_per_second:.1f}批次/s | "
                          f"剩余: {format_time(eta_seconds)}", end='', flush=True)
                    
                    # 每100个批次额外记录到日志
                    if batch_idx % 100 == 0:
                        self.logger.info(f'\n分类训练进度 - 批次 {batch_idx+1}/{total_batches} ({progress_pct:.1f}%) | '
                                       f'损失: {current_loss:.6f} | 准确率: {current_acc:.4f} | '
                                       f'速度: {batches_per_second:.1f}批次/s')
        
        # 完成后换行
        print()
        
        if self.train_loader is not None:
            avg_loss = total_loss / len(self.train_loader)
        else:
            avg_loss = total_loss
        avg_acc = total_correct / max(total_samples, 1)
        
        # 记录TensorBoard指标
        if self.tb_writer is not None:
            # 记录分类损失和准确率
            classification_metrics = {
                'Loss': avg_loss,
                'Accuracy': avg_acc
            }
            self.log_metrics_to_tensorboard(classification_metrics, epoch, 'Classification_Train')
            
            # 记录学习率
            self.log_learning_rate_to_tensorboard(epoch)
            
            # 每10个epoch记录一次模型参数
            if epoch % 10 == 0:
                self.log_model_parameters_to_tensorboard(epoch)
        
        return avg_loss, avg_acc
    
    def validate_classification_epoch(self, epoch: int = 0) -> Tuple[float, float]:
        """验证分类模型"""
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        if self.val_loader is not None:
            with torch.no_grad():
                for batch in self.val_loader:
                    features, labels, indices_lists, is_real_masks, source_datasets = batch
                    features = features.to(self.device)
                    labels = labels.to(self.device)
                    
                    # 增强特征
                    enhanced_features = self.enhance_features_for_classification(features, source_datasets)
                    
                    # 分类 - 使用完整特征
                    cls_outputs = self.model(enhanced_features)
                    
                    if 'classification' in cls_outputs:
                        cls_loss = self.cls_criterion(cls_outputs['classification'], labels)
                        total_loss += cls_loss.item()
                        
                        _, predicted = torch.max(cls_outputs['classification'].data, 1)
                        total_correct += (predicted == labels).sum().item()
                        total_samples += labels.size(0)
        
        if self.val_loader is not None:
            avg_loss = total_loss / len(self.val_loader)
        else:
            avg_loss = 0.0
        avg_acc = total_correct / max(total_samples, 1)
        
        # 记录TensorBoard验证指标
        if self.tb_writer is not None:
            validation_metrics = {
                'Loss': avg_loss,
                'Accuracy': avg_acc
            }
            self.log_metrics_to_tensorboard(validation_metrics, epoch, 'Classification_Validation')
        
        return avg_loss, avg_acc
    
    def enhance_features_for_classification(self, features: torch.Tensor, source_datasets: list) -> torch.Tensor:
    # ...existing code...
        enhanced_features = features.clone()
        
        for i, dataset_name in enumerate(source_datasets):
            # ...existing code...
                sample_features = features[i:i+1]  # [1, seq_len, channels]
                common_indices = self.get_common_indices()
                common_features = sample_features[:, :, common_indices]  # [1, seq_len, 7]
                
                # 生成EEG特征 - 使用多通道模式分别生成每个通道
                self.model.set_mode('generation')
                
                # 多通道模式：分别生成每个EEG和Eye通道
                generated_eeg_channels = []
                for eeg_idx in range(1, 6):  # EEG_1 到 EEG_5
                    task_name = f'C_to_EEG_{eeg_idx}'
                    try:
                        if hasattr(self.model, 'get_generation_output'):
                            eeg_channel = self.model.get_generation_output(common_features, task_name)
                        else:
                            # 对于没有get_generation_output方法的模型，使用直接调用
                            if hasattr(self.model, 'channel_models'):
                                # 这是multi_itransformer模型，需要转换channel_name
                                channel_name = self._get_channel_name_from_task(task_name)
                                eeg_channel = self.model(common_features, channel_name)
                            else:
                                # 其他模型直接使用task_name
                                eeg_channel = self.model(common_features, task_name)
                        if eeg_channel is not None:
                            generated_eeg_channels.append(eeg_channel)
                    except Exception as e:
                        self.logger.warning(f"生成 {task_name} 时出错: {e}")
                        # 使用零填充作为备用
                        generated_eeg_channels.append(torch.zeros_like(common_features[:, :, 0:1]))
                
                # 拼接所有EEG通道 [1, seq_len, 5]
                if generated_eeg_channels:
                    generated_eeg = torch.cat(generated_eeg_channels, dim=-1)
                    eeg_indices = self.get_eeg_indices()
                    enhanced_features[i:i+1, :, eeg_indices] = generated_eeg
                
                # 生成Eye特征
                generated_eye_channels = []
                for eye_idx in range(1, 4):  # Eye_1 到 Eye_3
                    task_name = f'C_to_Eye_{eye_idx}'
                    try:
                        if hasattr(self.model, 'get_generation_output'):
                            eye_channel = self.model.get_generation_output(common_features, task_name)
                        else:
                            # 对于没有get_generation_output方法的模型，使用直接调用
                            if hasattr(self.model, 'channel_models'):
                                # 这是multi_itransformer模型，需要转换channel_name
                                channel_name = self._get_channel_name_from_task(task_name)
                                eye_channel = self.model(common_features, channel_name)
                            else:
                                # 其他模型直接使用task_name
                                eye_channel = self.model(common_features, task_name)
                        if eye_channel is not None:
                            generated_eye_channels.append(eye_channel)
                    except Exception as e:
                        self.logger.warning(f"生成 {task_name} 时出错: {e}")
                        # 使用零填充作为备用
                        generated_eye_channels.append(torch.zeros_like(common_features[:, :, 0:1]))
                
                # 拼接所有Eye通道 [1, seq_len, 3]
                if generated_eye_channels:
                    generated_eye = torch.cat(generated_eye_channels, dim=-1)
                    eye_indices = self.get_eye_indices()
                    enhanced_features[i:i+1, :, eye_indices] = generated_eye
                
                # 切换回分类模式
                self.model.set_mode('classification')
        
        return enhanced_features
    
    def calculate_epoch_metrics_fallback(self, task_name: str) -> Dict[str, float]:
        """后备的epoch指标计算方法 - 使用完整验证集计算指标"""
        self.logger.info(f"开始后备指标计算，任务: {task_name}")
        self.model.eval()
        all_generated = []
        all_targets = []
        batch_count = 0
        
        # 判断任务类型，确定使用哪个验证集
        feature_name = task_name.replace('C_to_', '')
        eeg_features = ['alpha_tp9']
        eye_features = ['distance_to_eye_center']
        
        is_eeg_task = (feature_name in eeg_features or task_name.startswith('C_to_EEG'))
        is_eye_task = (feature_name in eye_features or task_name.startswith('C_to_Eye'))
        
        # 选择对应的验证集
        if is_eeg_task:
            target_val_loader = self.val_loaders.get('FM')
            target_dataset = 'FM'
        elif is_eye_task:
            target_val_loader = self.val_loaders.get('OD')
            target_dataset = 'OD'
        else:
            self.logger.warning(f"未知任务类型: {task_name}")
            return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0, 'Inference_Time_ms': 0.0}
        
        if target_val_loader is None:
            self.logger.warning(f"找不到{target_dataset}的验证集")
            return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0, 'Inference_Time_ms': 0.0}
        
        self.logger.info(f"使用{target_dataset}验证集计算指标，预计处理所有批次")
        
        with torch.no_grad():
            # 使用对应的验证集进行指标计算
            for batch in target_val_loader:
                features, labels, indices_lists, is_real_masks, source_datasets = batch
                features = features.to(self.device)  # 保持 [B, T, F] 格式
                batch_size = features.shape[0]
                batch_count += 1
                
                self.logger.debug(f"处理批次 {batch_count}: features形状 {features.shape}, 包含 {batch_size} 个样本")
                
                # 提取目标特征
                if is_eeg_task:
                    if feature_name in eeg_features:
                        # 真实特征名 C_to_alpha_tp9, C_to_beta_tp9, etc.
                        channel_idx = eeg_features.index(feature_name)
                        target_channel_start = 7 + channel_idx
                        target_features = features[:, :, target_channel_start:target_channel_start+1]  # [B, T, 1]
                    else:
                        # 其他EEG任务格式
                        eeg_indices = self.get_eeg_indices()
                        target_features = features[:, :, eeg_indices]  # [B, T, n_eeg_channels]
                elif is_eye_task:
                    if feature_name in eye_features:
                        # 真实特征名
                        channel_idx = eye_features.index(feature_name)
                        target_channel_start = self.feature_names.index(feature_name)

                        target_features = features[:, :, target_channel_start:target_channel_start+1]  # [B, T, 1]
                    else:
                        # 其他Eye任务格式
                        eye_indices = self.get_eye_indices()
                        target_features = features[:, :, eye_indices]  # [B, T, n_eye_channels]
                
                # 提取公共特征
                common_indices = self.get_common_indices()
                common_features = features[:, :, common_indices]  # [B, T, 7]
                
                try:
                    # 使用正确的模型调用方式
                    if hasattr(self.model, 'channel_models'):
                        # TimeMixer模式：使用channel_models
                        if hasattr(self.model, 'get_generation_output'):
                            generated = self.model.get_generation_output(common_features, task_name)
                        else:
                            generated = self.model(common_features, task_name)
                    elif hasattr(self.model, 'eeg_generators') and is_eeg_task:
                        # 多通道RGAN模式
                        if hasattr(self.model, 'get_generation_output'):
                            generated = self.model.get_generation_output(common_features, task_name)
                        else:
                            generated = self.model(common_features, task_name)
                    elif hasattr(self.model, 'eye_generators') and is_eye_task:
                        # 多通道RGAN模式
                        if hasattr(self.model, 'get_generation_output'):
                            generated = self.model.get_generation_output(common_features, task_name)
                        else:
                            generated = self.model(common_features, task_name)
                    else:
                        # 原有的单模型或其他算法模式
                        gen_outputs = self.model(common_features, task_name)
                        if isinstance(gen_outputs, dict) and 'generated' in gen_outputs:
                            generated = gen_outputs['generated']
                        elif isinstance(gen_outputs, torch.Tensor):
                            generated = gen_outputs
                        else:
                            continue
                    
                    if generated is not None:
                        self.logger.debug(f"批次 {batch_count} - 生成数据形状: {generated.shape}, 目标数据形状: {target_features.shape}")
                        all_generated.append(generated.detach())
                        all_targets.append(target_features.detach())
                    
                except Exception as e:
                    self.logger.warning(f"批次 {batch_count} 处理失败: {e}")
                    continue
        
        # 切换回训练模式
        self.model.train()
        
        # 计算指标
        if all_generated and all_targets:
            try:
                generated_concat = torch.cat(all_generated, dim=0)
                targets_concat = torch.cat(all_targets, dim=0)
                total_samples = generated_concat.shape[0]
                self.logger.debug(f"后备指标计算完成: 处理了 {batch_count} 个批次，总共 {total_samples} 个样本")
                self.logger.debug(f"数据形状验证: 生成数据 {generated_concat.shape}, 目标数据 {targets_concat.shape}")
                return self.calculate_generation_metrics(generated_concat, targets_concat, task_name)
            except Exception as e:
                self.logger.warning(f"后备指标计算失败: {e}")
        
        # 如果一切都失败了，返回默认值
        self.logger.warning("所有指标计算方法都失败，返回默认值")
        return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0, 'Inference_Time_ms': 0.0}
    
    def calculate_dtw_distance(self, seq1: np.ndarray, seq2: np.ndarray) -> float:
        """计算DTW距离 - 简化版本"""
        # 使用欧几里得距离作为局部距离
        n, m = len(seq1), len(seq2)
        
        # 创建DTW矩阵
        dtw_matrix = np.full((n + 1, m + 1), np.inf)
        dtw_matrix[0, 0] = 0
        
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = euclidean(seq1[i-1], seq2[j-1])
                dtw_matrix[i, j] = cost + min(
                    dtw_matrix[i-1, j],      # 插入
                    dtw_matrix[i, j-1],      # 删除  
                    dtw_matrix[i-1, j-1]     # 匹配
                )
        
        return dtw_matrix[n, m]
    
    def _debug_data_shapes(self, generated_list, targets_list, task_name):
        """调试数据形状的辅助函数"""
        self.logger.info(f"=== 调试数据形状 - 任务: {task_name} ===")
        self.logger.info(f"收集到的张量数量: {len(generated_list)}")
        
        if generated_list:
            for i, (gen, target) in enumerate(zip(generated_list[:3], targets_list[:3])):  # 只检查前3个
                self.logger.info(f"张量 {i}:")
                self.logger.info(f"  生成数据形状: {gen.shape}")
                self.logger.info(f"  目标数据形状: {target.shape}")
                self.logger.info(f"  生成数据设备: {gen.device}")
                self.logger.info(f"  目标数据设备: {target.device}")
                
                # 检查数据范围
                gen_cpu = gen.detach().cpu()
                target_cpu = target.detach().cpu()
                self.logger.info(f"  生成数据范围: [{gen_cpu.min():.4f}, {gen_cpu.max():.4f}]")
                self.logger.info(f"  目标数据范围: [{target_cpu.min():.4f}, {target_cpu.max():.4f}]")
        
        self.logger.info("=" * 50)
        
    def calculate_generation_metrics(self, generated: torch.Tensor, target: torch.Tensor, task_name: Optional[str] = None) -> Dict[str, float]:
        """计算生成模型的评估指标"""
        # 检查task_name是否为None或空，提供默认值
        if not task_name:
            task_name = "C_to_alpha_tp9"  # 提供一个默认的任务名
            self.logger.warning(f"task_name为空，使用默认值: {task_name}")
        
        # 转换为numpy数组
        gen_np = generated.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        
        self.logger.debug(f"数据转换为numpy - 生成数据形状: {gen_np.shape}, 目标数据形状: {target_np.shape}")
        self.logger.debug(f"生成数据范围: [{gen_np.min():.4f}, {gen_np.max():.4f}]")
        self.logger.debug(f"目标数据范围: [{target_np.min():.4f}, {target_np.max():.4f}]")
        
        metrics = {}
        
        # 计算推理时间
        start_time = time.time()
        with torch.no_grad():
            try:
                # 为推理时间测试创建正确的输入格式
                if task_name.startswith('C_to_EEG') or task_name.startswith('C_to_Eye') or task_name.startswith('C_to_'):
                    # 生成模型需要公共特征作为输入 [1, T, 7]
                    test_input = torch.randn(1, generated.shape[1], 7).to(generated.device)
                    if hasattr(self.model, 'get_generation_output'):
                        # 多通道模式
                        _ = self.model.get_generation_output(test_input, task_name)
                    else:
                        # 单模型模式，对于多通道itransformer需要转换task_name为channel_name
                        if hasattr(self.model, 'channel_models'):
                            # 这是multi_itransformer模型，需要转换channel_name
                            if task_name == 'C_to_eeg_feature':
                                channel_name = 'EEG_1'
                            elif task_name == 'C_to_eye_feature':
                                channel_name = 'Eye_1'
                            else:
                                # 尝试从task_name推导channel_name
                                if 'eeg' in task_name.lower():
                                    channel_name = 'EEG_1'
                                elif 'eye' in task_name.lower():
                                    channel_name = 'Eye_1'
                                else:
                                    channel_name = 'EEG_1'  # 默认值
                            _ = self.model(test_input, channel_name)
                        else:
                            # 其他模型直接使用task_name
                            _ = self.model(test_input, task_name)
                else:
                    # 分类模型可以直接使用生成的特征
                    _ = self.model(generated[:1])
            except Exception as e:
                self.logger.debug(f"推理时间测试失败: {e}")
        inference_time = (time.time() - start_time) * 1000  # 转换为毫秒
        
        # 对每个样本计算指标，然后平均
        mse_list, mae_list, pearson_list, dtw_list, wasserstein_list = [], [], [], [], []
        
        # 确保数据维度一致
        self.logger.info(f"开始计算指标: 生成数据形状 {gen_np.shape}, 目标数据形状 {target_np.shape}")

        if gen_np.shape != target_np.shape:
            self.logger.error(f"数据形状不匹配: 生成 {gen_np.shape} vs 目标 {target_np.shape}")
            return {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0, 'DTW': 0.0, 'Wasserstein': 0.0, 'Inference_Time_ms': float(inference_time)}

        # 遍历每个样本计算指标
        for i in range(gen_np.shape[0]):
            gen_sample = gen_np[i]  # [seq_len, channels] 期望形状
            target_sample = target_np[i]

            self.logger.debug(f"样本 {i}: 原始生成形状 {gen_sample.shape}, 原始目标形状 {target_sample.shape}")

            # 确保数据是2D: [seq_len, channels]
            if len(gen_sample.shape) == 3:
                # 如果是3D，压缩多余的维度
                gen_sample = gen_sample.squeeze()
                target_sample = target_sample.squeeze()

            # 检查数据形状是否合理
            if len(gen_sample.shape) == 1:
                # 如果是1D，转换为 [seq_len, 1]
                gen_sample = gen_sample.reshape(-1, 1)
                target_sample = target_sample.reshape(-1, 1)
            elif len(gen_sample.shape) == 2:
                # 如果第一个维度小于第二个维度，可能是 [channels, seq_len]，需要转置
                if gen_sample.shape[0] < gen_sample.shape[1] and gen_sample.shape[0] <= 8:  # 检查是否为通道数
                    self.logger.debug(f"检测到可能的维度错误: {gen_sample.shape}, 执行转置")
                    gen_sample = gen_sample.T  # [seq_len, channels]
                    target_sample = target_sample.T

            # 验证最终形状是否合理（seq_len应该是320或接近）
            seq_len, n_channels = gen_sample.shape
            self.logger.debug(f"样本 {i}: 处理后形状 {gen_sample.shape}")

            if seq_len < 50:  # 如果时间序列长度太短，可能形状有误
                self.logger.warning(f"样本 {i}: 时间序列长度异常 {seq_len}，期望320左右")
                # 尝试转置
                if n_channels > seq_len:
                    gen_sample = gen_sample.T
                    target_sample = target_sample.T
                    seq_len, n_channels = gen_sample.shape
                    self.logger.info(f"转置后形状: [{seq_len}, {n_channels}]")

            # 1. MSE 和 MAE
            mse = mean_squared_error(target_sample.flatten(), gen_sample.flatten())
            mae = mean_absolute_error(target_sample.flatten(), gen_sample.flatten())
            mse_list.append(mse)
            mae_list.append(mae)

            # 2. Pearson相关系数 - 对每个通道计算后平均
            pearson_scores = []
            for c in range(gen_sample.shape[1]):
                # 更严格的常数检查
                gen_std = np.std(gen_sample[:, c])
                target_std = np.std(target_sample[:, c])

                # 检查是否为常数数组（标准差极小）
                if gen_std > 1e-6 and target_std > 1e-6:
                    # 额外检查：确保数组不是所有值都相同
                    gen_unique = np.unique(gen_sample[:, c])
                    target_unique = np.unique(target_sample[:, c])

                    if len(gen_unique) > 1 and len(target_unique) > 1:
                        try:
                            # 使用警告过滤器抑制ConstantInputWarning
                            with warnings.catch_warnings():
                                warnings.filterwarnings('ignore', category=RuntimeWarning)
                                warnings.filterwarnings('ignore', message='An input array is constant')
                                corr_result = stats.pearsonr(gen_sample[:, c], target_sample[:, c])

                            # pearsonr返回(correlation, p_value)元组，我们只要相关系数
                            if isinstance(corr_result, tuple):
                                corr = corr_result[0]
                            else:
                                corr = corr_result

                            # 确保corr是数值类型且有效
                            if isinstance(corr, (int, float)) and not np.isnan(float(corr)) and np.isfinite(float(corr)):
                                pearson_scores.append(abs(float(corr)))
                        except Exception:
                            # 如果计算失败，跳过这个通道
                            continue
            pearson_list.append(np.mean(pearson_scores) if pearson_scores else 0.0)

            # 检查是否需要计算耗时的指标
            eval_cfg = self.config.get('evaluation', {}) if hasattr(self, 'config') else {}
            
            # 在测试模式下或训练评估启用时计算完整指标
            is_test_mode = getattr(self, 'run_mode', 'train') == 'test'
            test_eval_cfg = eval_cfg.get('test_evaluation', {})
            training_eval_cfg = eval_cfg.get('training_evaluation', {})
            
            compute_dtw = False
            compute_wasserstein = False
            
            if is_test_mode:
                # 测试模式：使用test_evaluation配置
                compute_dtw = test_eval_cfg.get('compute_dtw', True)
                compute_wasserstein = test_eval_cfg.get('compute_wasserstein', True)
            else:
                # 训练模式：检查training_evaluation或回退到全局配置
                if training_eval_cfg.get('enabled', False):
                    compute_dtw = eval_cfg.get('compute_dtw', False)
                    compute_wasserstein = eval_cfg.get('compute_wasserstein', False)

            # 3. DTW距离 - 对每个通道计算后平均
            if compute_dtw:
                dtw_scores = []
                try:
                    # 限制DTW计算的样本数以加速
                    dtw_sample_limit = min(50, seq_len)  # 最多计算50个时间点
                    step = max(1, seq_len // dtw_sample_limit)
                    
                    for c in range(min(3, gen_sample.shape[1])):  # 限制通道数以避免计算过慢
                        # 下采样以加速DTW计算
                        gen_downsampled = gen_sample[::step, c]
                        target_downsampled = target_sample[::step, c]
                        
                        dtw_dist = self.calculate_dtw_distance(
                            gen_downsampled.reshape(-1, 1), 
                            target_downsampled.reshape(-1, 1)
                        )
                        dtw_scores.append(dtw_dist)
                        self.logger.debug(f"DTW计算完成，通道{c}: {dtw_dist:.6f}")
                    
                    dtw_result = np.mean(dtw_scores) if dtw_scores else 0.0
                    dtw_list.append(dtw_result)
                    self.logger.debug(f"样本{i} DTW平均值: {dtw_result:.6f}")
                except Exception as e:
                    self.logger.warning(f"DTW计算失败: {e}")
                    dtw_list.append(0.0)
            else:
                dtw_list.append(0.0)  # 跳过DTW计算

            # 4. Wasserstein距离 - 对每个通道计算后平均
            if compute_wasserstein:
                wasserstein_scores = []
                for c in range(gen_sample.shape[1]):
                    try:
                        wd = wasserstein_distance(gen_sample[:, c], target_sample[:, c])
                        wasserstein_scores.append(wd)
                        self.logger.debug(f"Wasserstein计算完成，通道{c}: {wd:.6f}")
                    except Exception as e:
                        self.logger.warning(f"Wasserstein计算失败，通道{c}: {e}")
                        continue
                
                wass_result = np.mean(wasserstein_scores) if wasserstein_scores else 0.0
                wasserstein_list.append(wass_result)
                self.logger.debug(f"样本{i} Wasserstein平均值: {wass_result:.6f}")
            else:
                wasserstein_list.append(0.0)  # 跳过Wasserstein计算
        
        # 计算所有样本的平均指标
        metrics = {
            'MSE': float(np.mean(mse_list)) if mse_list else 0.0,
            'MAE': float(np.mean(mae_list)) if mae_list else 0.0,
            'Pearson_r': float(np.mean(pearson_list)) if pearson_list else 0.0,
            'DTW': float(np.mean(dtw_list)) if dtw_list else 0.0,
            'Wasserstein': float(np.mean(wasserstein_list)) if wasserstein_list else 0.0,
            'Inference_Time_ms': float(inference_time)
        }
        
        return metrics
    
    def log_generation_metrics(self, metrics: Dict[str, float], task_name: str, epoch: int):
        """记录生成指标"""
        self.logger.info(f"\n{task_name} Epoch {epoch} 生成指标:")
        self.logger.info(f"  MSE: {metrics['MSE']:.6f} (越小越好)")
        self.logger.info(f"  MAE: {metrics['MAE']:.6f} (越小越好)")
        self.logger.info(f"  Pearson r: {metrics['Pearson_r']:.6f} (越接近1越好)")
        self.logger.info(f"  DTW: {metrics['DTW']:.6f} (越小越好)")
        self.logger.info(f"  Wasserstein: {metrics['Wasserstein']:.6f} (越小越好)")
        self.logger.info(f"  推理时间: {metrics['Inference_Time_ms']:.2f} ms")
    
    def save_generation_metrics(self, all_metrics: Dict[str, Dict[str, float]], task_name: str):
        """保存生成指标到CSV文件"""
        try:
            # 准备数据
            data = []
            for epoch, metrics in all_metrics.items():
                row: Dict[str, Any] = {'Algorithm': self.algorithm, 'Task': task_name, 'Epoch': epoch}
                for key, value in metrics.items():
                    row[key] = value
                data.append(row)
            
            # 创建DataFrame并保存
            df = pd.DataFrame(data)
            csv_path = f'generation_metrics_{self.algorithm}_{task_name}.csv'
            df.to_csv(csv_path, index=False)
            self.logger.info(f"生成指标已保存到: {csv_path}")
            
        except Exception as e:
            self.logger.warning(f"保存生成指标时出错: {str(e)}")
    
    def train(self):
        """
        新的训练流程 - 仅生成模型训练和测试：
        1. 训练C→EEG和C→Eye生成模型
        2. 测试生成模型性能（不进行分类）
        """
        # 检查运行模式
        if self.run_mode == 'test':
            self.logger.info("检测到测试模式，执行模型测试...")
            return self.test_models()
        
        self.logger.info("开始生成模型训练+测试...")
        
        # 记录超参数到TensorBoard
        if self.tb_writer is not None:
            hparams = {
                'algorithm': self.algorithm if self.algorithm else 'unknown',
                'learning_rate': self.config.get('learning_rate', 0.001),
                'generation_epochs': self.generation_epochs,
                'classification_epochs': self.classification_epochs,
                'batch_size': self.config.get('batch_size', 32),
                'device': str(self.device),
                'multi_channel': True  # 所有算法都是多通道
            }
            try:
                # 记录超参数（简化版本，避免复杂数据类型）
                hparams_str = {k: str(v) for k, v in hparams.items()}
                self.tb_writer.add_text('Hyperparameters', str(hparams_str), 0)
                self.logger.info(f"TensorBoard超参数已记录: {hparams}")
            except Exception as e:
                self.logger.warning(f"记录超参数到TensorBoard时出错: {e}")
        
        # 创建检查点目录
        os.makedirs("checkpoints", exist_ok=True)
        
        # 阶段1：训练生成模型
        self.logger.info("=" * 50)
        self.logger.info("阶段1：训练C→H生成模型")
        self.logger.info("=" * 50)
        self.train_generation_models()
        
        # 阶段2：测试生成模型（不进行分类训练）
        self.logger.info("=" * 50)
        self.logger.info("阶段2：测试生成模型性能")
        self.logger.info("=" * 50)
        self.test_generation_models()
        
        # 关闭TensorBoard writer
        if self.tb_writer is not None:
            self.logger.info("正在关闭TensorBoard writer...")
            self.close_tensorboard()
        
        self.logger.info("生成模型训练+测试流程结束!")

    def test_generation_models(self):
        """测试生成模型性能（不进行分类）"""
        # 检查是否在原始数据测试模式
        if self.model is None:
            self.logger.info("原始数据测试模式 - 跳过生成模型测试")
            return
            
        self.logger.info("开始测试生成模型性能...")
        
        # 设置为生成模式
        self.model.set_mode('generation')
        
        # 使用验证数据测试生成质量
        if self.val_loader is None:
            self.logger.warning("没有验证数据，跳过生成模型测试")
            return
        
        generation_metrics = {}
        
        # 测试每个任务的生成质量
        if hasattr(self.model, 'eeg_generators'):
            # 多通道模型测试
            tasks = []
            for i in range(1, 6):
                tasks.append(f'C_to_EEG_{i}')
            for i in range(1, 4):
                tasks.append(f'C_to_Eye_{i}')
        else:
            # 单模型测试
            tasks = ['C_to_EEG', 'C_to_Eye']
        
        with torch.no_grad():
            for task_name in tasks:
                self.logger.info(f"测试 {task_name} 生成质量...")
                task_metrics = self.validate_generation_epoch(task_name)
                generation_metrics[task_name] = task_metrics
                if isinstance(task_metrics, dict):
                    self.logger.info(f"{task_name} 测试指标 - MSE: {task_metrics.get('mse', 0.0):.6f}, DTW: {task_metrics.get('dtw', 0.0):.6f}, Wasserstein: {task_metrics.get('wasserstein', 0.0):.6f}")
                else:
                    self.logger.info(f"{task_name} 测试损失: {task_metrics:.6f}")
        
        # 保存测试结果
        self.logger.info("=" * 50)
        self.logger.info("生成模型测试结果汇总:")
        for task_name, metrics in generation_metrics.items():
            if isinstance(metrics, dict):
                self.logger.info(f"  {task_name}: MSE {metrics.get('mse', 0.0):.6f}, DTW {metrics.get('dtw', 0.0):.6f}, Wasserstein {metrics.get('wasserstein', 0.0):.6f}")
            else:
                self.logger.info(f"  {task_name}: 测试损失 {metrics:.6f}")
        self.logger.info("=" * 50)

    def train_generation_models(self):
        """训练C→EEG和C→Eye生成模型 - 多通道模式"""
        if hasattr(self.model, 'set_mode'):
            self.model.set_mode('generation')
        
        # 检查是否为多通道模型
        if hasattr(self.model, 'eeg_generators') or hasattr(self.model, 'channel_models'):
            if hasattr(self.model, 'channel_models'):
                if self.algorithm == 'multi_timemixer':
                    self.logger.info("使用多通道TimeMixer模型")
                elif self.algorithm == 'multi_itransformer':
                    self.logger.info("使用多通道iTransformer模型")
                elif self.algorithm == 'multi_tsautoencoder':
                    self.logger.info("使用多通道TSAutoEncoder模型")
                else:
                    self.logger.info(f"使用多通道{self.algorithm}模型")
            else:
                self.logger.info("使用多通道RGAN模型")
            self.train_multi_channel_generation()
    
    def train_multi_channel_generation(self):
        """训练多通道生成模型"""
        # 根据train_channels参数选择要训练的通道
        eeg_tasks = ['C_to_alpha_tp9']
        eye_tasks = ['C_to_distance_to_eye_center']
        
        if self.train_channels == 'eeg':
            all_tasks = eeg_tasks
            self.logger.info("只训练EEG通道: alpha_tp9")
        elif self.train_channels == 'eye':
            all_tasks = eye_tasks
            self.logger.info("只训练Eye通道: distance_to_eye_center")
        else:  # 'both'
            all_tasks = eeg_tasks + eye_tasks
            self.logger.info("训练所有通道: alpha_tp9 和 distance_to_eye_center")
        
        all_channel_metrics = {}
        # 添加总体进度条
        task_pbar = tqdm(all_tasks, 
                        desc="多通道生成模型训练", 
                        unit="channel",
                        position=0,
                        leave=True)
        
        for task_name in task_pbar:
            task_pbar.set_description(f"训练通道: {task_name}")
            self.logger.info(f"开始训练任务: {task_name}")
            
            # 判断模型类型并获取相应的模型组件
            if hasattr(self.model, 'channel_models'):
                # 多通道模型（TimeMixer、iTransformer、TSAutoEncoder等）
                channel_name = self._get_channel_name_from_task(task_name)
                if channel_name not in self.model.channel_models:
                    self.logger.warning(f"跳过未配置的通道: {channel_name}")
                    continue
                    
                # 训练多通道模型的单个通道
                channel_metrics = self._train_timemixer_channel(task_name, channel_name)
                
            elif hasattr(self.model, 'eeg_generators'):
                # RGAN模型 - 保持原有逻辑
                channel_metrics = {}
                
                # 为该通道创建独立的优化器
                if any(eeg_feat in task_name for eeg_feat in EEG_FEATURES):
                    # 从任务名提取特征名
                    feature_name = task_name.replace('C_to_', '')
                    generator = self.model.eeg_generators[feature_name]
                    discriminator = self.model.eeg_discriminators[feature_name]
                    channel_name = feature_name  # 定义channel_name
                else:  # Eye特征
                    feature_name = task_name.replace('C_to_', '')
                    generator = self.model.eye_generators[feature_name]
                    discriminator = self.model.eye_discriminators[feature_name]
                    channel_name = feature_name  # 定义channel_name
                
                # 创建独立的优化器
                gen_optimizer = optim.Adam(generator.parameters(), lr=0.0002)
                disc_optimizer = optim.Adam(discriminator.parameters(), lr=0.0002)
                
                # 初始化最佳模型跟踪变量
                best_val_loss = float('inf')
                best_epoch = -1
                
                # 训练该通道
                epoch_pbar = tqdm(range(self.generation_epochs), 
                                desc=f"训练 {task_name}", 
                                unit="epoch",
                                position=1,
                                leave=False)
                
                for epoch in epoch_pbar:
                    # 更新进度条描述
                    epoch_pbar.set_description(f"训练 {task_name} - Epoch {epoch+1}/{self.generation_epochs}")
                    
                    # 训练生成器和判别器
                    train_loss = self.train_multi_channel_epoch(
                        task_name, generator, discriminator, gen_optimizer, disc_optimizer
                    )
                    
                    # 验证
                    val_metrics = self.validate_generation_epoch(task_name)
                    val_loss = val_metrics.get('mse', 0.0) if isinstance(val_metrics, dict) else val_metrics
                    
                    self.logger.info(f"验证指标 - Epoch {epoch+1}: MSE={val_metrics.get('mse', 0.0):.6f}, DTW={val_metrics.get('dtw', 0.0):.6f}, Wasserstein={val_metrics.get('wasserstein', 0.0):.6f}")
                    
                    # 保存最佳模型
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_epoch = epoch
                        # 立即保存当前最佳模型
                        self.save_channel_model(channel_name, generator, discriminator)
                        self.logger.info(f"保存最佳模型: {task_name} Epoch {epoch+1}, Val Loss: {val_loss:.6f}")
                    
                    # 每10个epoch也保存一次检查点
                    if epoch % 10 == 0:
                        checkpoint_channel_name = f"{channel_name}_epoch_{epoch}"
                        self.save_channel_model(checkpoint_channel_name, generator, discriminator)
                        self.logger.debug(f"保存检查点: {checkpoint_channel_name}")
                    
                    # 检查训练时评估配置
                    eval_cfg = self.config.get('evaluation', {}) if hasattr(self, 'config') else {}
                    training_eval_cfg = eval_cfg.get('training_evaluation', {})
                    training_eval_enabled = training_eval_cfg.get('enabled', False)
                    
                    # 只在最后一个epoch或者训练评估启用时才进行评估
                    is_final_epoch = (epoch == self.generation_epochs - 1)
                    should_evaluate = is_final_epoch or training_eval_enabled
                    
                    # 计算指标用于TensorBoard记录 (根据评估间隔)
                    if should_evaluate:
                        train_metrics = self.calculate_epoch_metrics_fallback(task_name)
                        self.logger.info(f"Epoch {epoch}: 完成评估 (最终epoch评估)")
                    else:
                        train_metrics = {}  # 跳过复杂评估
                        self.logger.debug(f"Epoch {epoch}: 跳过评估 (训练时禁用详细评估)")
                    
                    # 记录TensorBoard指标
                    if self.tb_writer is not None:
                        # 记录训练损失
                        self.log_metrics_to_tensorboard({'Loss': train_loss}, epoch, 'Generation_Train', task_name)
                        
                        # 记录生成指标
                        if train_metrics:
                            self.log_metrics_to_tensorboard(train_metrics, epoch, 'Generation_Metrics', task_name)
                        
                        # 记录学习率
                        self.tb_writer.add_scalar(f"Learning_Rate/{task_name}_generator", gen_optimizer.param_groups[0]['lr'], epoch)
                        self.tb_writer.add_scalar(f"Learning_Rate/{task_name}_discriminator", disc_optimizer.param_groups[0]['lr'], epoch)
                        
                        # 每10个epoch记录一次模型参数
                        if epoch % 10 == 0:
                            # 记录生成器参数
                            for name, param in generator.named_parameters():
                                if param.requires_grad and param.grad is not None:
                                    self.tb_writer.add_histogram(f"Generator_Parameters/{task_name}_{name}", param.data, epoch)
                                    self.tb_writer.add_histogram(f"Generator_Gradients/{task_name}_{name}", param.grad, epoch)
                            
                            # 记录判别器参数
                            for name, param in discriminator.named_parameters():
                                if param.requires_grad and param.grad is not None:
                                    self.tb_writer.add_histogram(f"Discriminator_Parameters/{task_name}_{name}", param.data, epoch)
                                    self.tb_writer.add_histogram(f"Discriminator_Gradients/{task_name}_{name}", param.grad, epoch)
                        
                        self.tb_writer.flush()
                    
                    # 更新epoch进度条显示
                    postfix_info = {
                        'Train Loss': f'{train_loss:.6f}',
                        'Val Loss': f'{val_loss:.6f}'
                    }
                    
                    if train_metrics:
                        postfix_info.update({
                            'MSE': f"{train_metrics.get('MSE', 0):.6f}",
                            'MAE': f"{train_metrics.get('MAE', 0):.6f}",
                            'Pearson': f"{train_metrics.get('Pearson_r', 0):.4f}"
                        })
                    
                    epoch_pbar.set_postfix(postfix_info)
                    
                    self.logger.info(f"{task_name} Epoch {epoch+1}: Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
                    
                    if train_metrics:
                        self.log_generation_metrics(train_metrics, task_name, epoch)
                        channel_metrics[f"epoch_{epoch}"] = train_metrics
                        if hasattr(self, 'generation_summary') and self.generation_summary is not None:
                            self.generation_summary.add_result(self.algorithm, channel_name, f"epoch_{epoch}", train_metrics)
                    
                    # 早停检查（已禁用用于公平对比）
                    # if early_stopping(val_loss, generator):
                    #     self.logger.info(f"{task_name} 早停于 epoch {epoch}")
                    #     break
                
                # 训练结束后保存最终模型（确保一定有模型保存）
                final_channel_name = f"{channel_name}_final"
                self.save_channel_model(final_channel_name, generator, discriminator)
                self.logger.info(f"保存最终模型: {final_channel_name}")
                
                # 同时保存为标准名称（用于后续加载）
                self.save_channel_model(channel_name, generator, discriminator)
                
                if channel_metrics:
                    self.save_generation_metrics(channel_metrics, task_name)
                    final_metrics = channel_metrics[max(channel_metrics.keys())]
                    if hasattr(self, 'generation_summary') and self.generation_summary is not None:
                        self.generation_summary.add_generation_summary(self.algorithm, task_name, final_metrics)
            
            else:
                self.logger.error(f"未知的模型类型，无法处理任务: {task_name}")
                continue
            
            all_channel_metrics[task_name] = channel_metrics
        
        # 计算所有通道的平均指标
        self.calculate_and_save_average_metrics(all_channel_metrics)
        
    
    def _get_channel_name_from_task(self, task_name: str) -> str:
        """从任务名获取通道名"""
        if task_name.startswith('C_to_'):
            feature_name = task_name.replace('C_to_', '')
            
            # 新格式：真实特征名到通道名的映射
            eeg_features = ['alpha_tp9']
            eye_features = ['distance_to_eye_center']
            
            if feature_name in eeg_features:
                # EEG特征映射到EEG_1, EEG_2等
                channel_idx = eeg_features.index(feature_name) + 1
                return f'EEG_{channel_idx}'
            elif feature_name in eye_features:
                # Eye特征映射到Eye_1, Eye_2等
                channel_idx = eye_features.index(feature_name) + 1
                return f'Eye_{channel_idx}'
                
        
        raise ValueError(f"未知任务格式: {task_name}")
    
    def _train_timemixer_channel(self, task_name: str, channel_name: str) -> Dict[str, float]:
        """训练多通道模型的单个通道"""
        if self.algorithm == 'multi_timemixer':
            self.logger.info(f"训练TimeMixer通道: {channel_name}")
        elif self.algorithm == 'multi_itransformer':
            self.logger.info(f"训练iTransformer通道: {channel_name}")
        elif self.algorithm == 'multi_tsautoencoder':
            self.logger.info(f"训练TSAutoEncoder通道: {channel_name}")
        else:
            self.logger.info(f"训练{self.algorithm}通道: {channel_name}")
        
        # 训练指定epoch数 - 使用与RGAN相同的tqdm格式
        final_metrics = {'MSE': 0.0, 'MAE': 0.0, 'Pearson_r': 0.0}
        channel_metrics = {}
        
        # 初始化最佳模型跟踪变量
        best_val_loss = float('inf')
        best_epoch = -1
        
        # 训练该通道 - 统一使用tqdm进度条格式
        epoch_pbar = tqdm(range(self.generation_epochs), 
                        desc=f"训练 {task_name}", 
                        unit="epoch",
                        position=1,
                        leave=False)
        
        for epoch in epoch_pbar:
            # 更新进度条描述
            epoch_pbar.set_description(f"训练 {task_name} - Epoch {epoch+1}/{self.generation_epochs}")
            
            # 训练一个epoch
            train_loss, train_metrics = self.train_generation_epoch(task_name, epoch)
            
            # 验证
            val_loss_result = self.validate_generation_epoch(task_name)
            val_loss = val_loss_result['mse'] if isinstance(val_loss_result, dict) and 'mse' in val_loss_result else val_loss_result
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                # 保存多通道模型的单个通道
                self.save_multi_channel_model(channel_name, task_name)
                self.logger.info(f"保存最佳多通道模型: {task_name} Epoch {epoch+1}, Val Loss: {val_loss:.6f}")
            
            # 每10个epoch也保存一次检查点
            if epoch % 10 == 0:
                checkpoint_name = f"{channel_name}_epoch_{epoch}"
                self.save_multi_channel_model(checkpoint_name, task_name)
                self.logger.debug(f"保存多通道检查点: {checkpoint_name}")
            
            # 检查训练时评估配置
            eval_cfg = self.config.get('evaluation', {}) if hasattr(self, 'config') else {}
            training_eval_cfg = eval_cfg.get('training_evaluation', {})
            training_eval_enabled = training_eval_cfg.get('enabled', False)
            
            # 只在最后一个epoch或者训练评估启用时才进行评估
            is_final_epoch = (epoch == self.generation_epochs - 1)
            should_evaluate = is_final_epoch or training_eval_enabled
            
            # 计算指标用于TensorBoard记录
            if should_evaluate:
                final_metrics = train_metrics
                self.logger.debug(f"Epoch {epoch}: 完成评估 (最终epoch评估)")
            else:
                self.logger.debug(f"Epoch {epoch}: 跳过评估 (训练时禁用详细评估)")
            
            # 记录TensorBoard指标
            if self.tb_writer is not None:
                # 记录训练损失
                self.log_metrics_to_tensorboard({'Loss': train_loss}, epoch, 'Generation_Train', task_name)
                
                # 记录生成指标
                if train_metrics:
                    self.log_metrics_to_tensorboard(train_metrics, epoch, 'Generation_Metrics', task_name)
                
                # 记录模型参数
                if epoch % 10 == 0 and hasattr(self.model, 'channel_models') and channel_name in self.model.channel_models:
                    channel_model = self.model.channel_models[channel_name]
                    for name, param in channel_model.named_parameters():
                        if param.requires_grad and param.grad is not None:
                            self.tb_writer.add_histogram(f"Parameters/{task_name}_{name}", param.data, epoch)
                            self.tb_writer.add_histogram(f"Gradients/{task_name}_{name}", param.grad, epoch)
                
                self.tb_writer.flush()
            
            # 更新epoch进度条显示
            postfix_info = {
                'Train Loss': f'{train_loss:.6f}',
                'Val Loss': f'{val_loss:.6f}'
            }
            
            if train_metrics:
                postfix_info.update({
                    'MSE': f'{train_metrics.get("MSE", 0):.6f}',
                    'Pearson_r': f'{train_metrics.get("Pearson_r", 0):.4f}'
                })
            
            epoch_pbar.set_postfix(postfix_info)
            
            # 记录epoch结果
            if self.generation_summary and epoch % 10 == 0:
                self.generation_summary.add_result(self.algorithm, channel_name, f"epoch_{epoch}", train_metrics)
            
            channel_metrics[f"epoch_{epoch}"] = train_metrics
        
        # 训练结束后保存最终模型（确保一定有模型保存）
        final_channel_name = f"{channel_name}_final"
        self.save_multi_channel_model(final_channel_name, task_name)
        self.logger.info(f"保存最终多通道模型: {final_channel_name}")
        
        # 同时保存为标准名称（用于后续加载）
        self.save_multi_channel_model(channel_name, task_name)
        
        self.logger.info(f"{task_name} 训练完成")
        return channel_metrics
    
    def train_multi_channel_epoch(self, task_name, generator, discriminator, gen_optimizer, disc_optimizer):
        """训练单个通道的一个epoch"""
        generator.train()
        discriminator.train()
        
        total_loss = 0.0
        batch_count = 0
        
        # 根据任务获取对应的训练数据加载器
        train_loader = self.get_loader_for_task(task_name, 'train')
        if train_loader is None:
            self.logger.warning(f"无法获取任务{task_name}的训练数据加载器")
            return 0.0
        
        # 确定任务参数
        feature_name = task_name.replace('C_to_', '')
        eeg_features = ['alpha_tp9']
        eye_features = ['distance_to_eye_center']
        
        feature_name = task_name.replace('C_to_', '')
        if feature_name == 'alpha_tp9':
            target_dataset = 'FM'
            target_channel_start = 7  # 第8列
        elif feature_name == 'distance_to_eye_center':
            target_dataset = 'OD'
            target_channel_start = 7  # 第8列
        else:
            self.logger.warning(f"未知任务类型: {task_name}")
            return 0.0
        
        # 添加batch级别的进度条
        batch_pbar = tqdm(train_loader, 
                         desc=f"  {task_name} - 批次训练", 
                         unit="batch",
                         position=2,
                         leave=False)
        
        for batch in batch_pbar:
            features, labels, indices_lists, is_real_masks, source_datasets = batch
            features = features.to(self.device)  # 保持 [B, T, F] 格式
            
            batch_loss = 0.0
            valid_samples = 0
            
            # 处理批次中的每个样本
            for i, dataset_name in enumerate(source_datasets):
                if dataset_name != target_dataset:
                    continue
                
                sample_features = features[i:i+1]
                common_indices = self.get_common_indices()
                common_features = sample_features[:, :, common_indices]  # [1, T, 7]
                target_channel = sample_features[:, :, target_channel_start:target_channel_start+1]  # [1, T, 1]
                
                # 训练判别器
                disc_optimizer.zero_grad()
                
                # 真实数据
                real_pred = discriminator(target_channel)
                real_loss = nn.BCELoss()(real_pred, torch.ones_like(real_pred))
                
                # 生成假数据
                with torch.no_grad():
                    fake_data = generator(common_features)
                fake_pred = discriminator(fake_data)
                fake_loss = nn.BCELoss()(fake_pred, torch.zeros_like(fake_pred))
                
                disc_loss = real_loss + fake_loss
                disc_loss.backward()
                disc_optimizer.step()
                
                # 训练生成器
                gen_optimizer.zero_grad()
                
                fake_data = generator(common_features)
                fake_pred = discriminator(fake_data)
                
                # 生成器损失：对抗损失 + 重构损失
                adv_loss = nn.BCELoss()(fake_pred, torch.ones_like(fake_pred))
                recon_loss = nn.MSELoss()(fake_data, target_channel)
                gen_loss = adv_loss + 10.0 * recon_loss
                
                gen_loss.backward()
                gen_optimizer.step()
                
                batch_loss += gen_loss.item()
                valid_samples += 1
            
            if valid_samples > 0:
                avg_batch_loss = batch_loss / valid_samples
                total_loss += avg_batch_loss
                batch_count += 1
                
                # 更新进度条显示当前batch的loss
                batch_pbar.set_postfix({
                    'Batch Loss': f'{avg_batch_loss:.6f}',
                    'Valid Samples': valid_samples
                })
        
        return total_loss / max(batch_count, 1)
    
    def save_channel_model(self, channel_name, generator, discriminator):
        """保存单个通道的模型"""
        os.makedirs(f"checkpoints/{self.algorithm}", exist_ok=True)
        
        # 保存生成器
        gen_path = f"checkpoints/{self.algorithm}/{channel_name}_generator.pth"
        torch.save({
            'generator': generator.state_dict(),
            'channel_name': channel_name,
            'algorithm': self.algorithm
        }, gen_path)
        
        # 保存判别器
        disc_path = f"checkpoints/{self.algorithm}/{channel_name}_discriminator.pth"
        torch.save({
            'discriminator': discriminator.state_dict(),
            'channel_name': channel_name,
            'algorithm': self.algorithm
        }, disc_path)
        
        self.logger.info(f"通道 {channel_name} 模型已保存")
    
    def save_multi_channel_model(self, channel_name: str, task_name: str):
        """保存多通道模型的单个通道"""
        os.makedirs(f"checkpoints/{self.algorithm}", exist_ok=True)
        
        if hasattr(self.model, 'channel_models') and hasattr(self.model.channel_models, '__getitem__'):
            # 为TimeMixer, iTransformer, TSAutoEncoder等多通道模型保存
            try:
                # 获取对应的通道模型
                actual_channel_name = self._get_channel_name_from_task(task_name)
                if actual_channel_name in self.model.channel_models:
                    channel_model = self.model.channel_models[actual_channel_name]
                    
                    # 保存通道模型
                    model_path = f"checkpoints/{self.algorithm}/{channel_name}_generator.pth"
                    torch.save({
                        'model_state_dict': channel_model.state_dict(),
                        'channel_name': channel_name,
                        'task_name': task_name,
                        'algorithm': self.algorithm
                    }, model_path)
                    
                    self.logger.info(f"多通道模型 {channel_name} 已保存到: {model_path}")
                else:
                    self.logger.warning(f"找不到通道模型: {actual_channel_name}")
            except Exception as e:
                self.logger.error(f"保存多通道模型时出错: {e}")
        else:
            self.logger.warning(f"模型不支持多通道保存: {type(self.model)}")
    
    def calculate_and_save_average_metrics(self, all_channel_metrics):
        """计算并保存所有通道的平均指标"""
        self.logger.info("=" * 60)
        self.logger.info("计算多通道平均指标")
        self.logger.info("=" * 60)
        
        # 分别计算EEG和Eye的平均指标
        eeg_metrics = {}
        eye_metrics = {}
        
        # 收集EEG通道指标 - 根据实际训练的任务
        eeg_tasks = ['C_to_alpha_tp9']  # 实际的EEG任务
        eeg_channels_count = 0
        for task in eeg_tasks:
            if task in all_channel_metrics and all_channel_metrics[task]:
                eeg_channels_count += 1
                for epoch_key, metrics in all_channel_metrics[task].items():
                    if epoch_key not in eeg_metrics:
                        eeg_metrics[epoch_key] = []
                    eeg_metrics[epoch_key].append(metrics)
        
        # 收集Eye通道指标 - 根据实际训练的任务
        eye_tasks = ['C_to_distance_to_eye_center']  # 实际的Eye任务
        eye_channels_count = 0
        for task in eye_tasks:
            if task in all_channel_metrics and all_channel_metrics[task]:
                eye_channels_count += 1
                for epoch_key, metrics in all_channel_metrics[task].items():
                    if epoch_key not in eye_metrics:
                        eye_metrics[epoch_key] = []
                    eye_metrics[epoch_key].append(metrics)
        
        self.logger.info(f"成功收集到 {eeg_channels_count}/5 个EEG通道的指标")
        self.logger.info(f"成功收集到 {eye_channels_count}/3 个Eye通道的指标")
        
        # 计算EEG平均指标
        eeg_avg_metrics = {}
        for epoch_key, metrics_list in eeg_metrics.items():
            if metrics_list:
                avg_metrics = {}
                for metric_name in ['MSE', 'MAE', 'Pearson_r', 'DTW', 'Wasserstein', 'Inference_Time_ms']:
                    values = [m.get(metric_name, 0.0) for m in metrics_list if metric_name in m]
                    avg_metrics[metric_name] = np.mean(values) if values else 0.0
                eeg_avg_metrics[epoch_key] = avg_metrics
        
        # 计算Eye平均指标
        eye_avg_metrics = {}
        for epoch_key, metrics_list in eye_metrics.items():
            if metrics_list:
                avg_metrics = {}
                for metric_name in ['MSE', 'MAE', 'Pearson_r', 'DTW', 'Wasserstein', 'Inference_Time_ms']:
                    values = [m.get(metric_name, 0.0) for m in metrics_list if metric_name in m]
                    avg_metrics[metric_name] = np.mean(values) if values else 0.0
                eye_avg_metrics[epoch_key] = avg_metrics
        
        # 记录并保存EEG平均指标
        if eeg_avg_metrics:
            self.logger.info(f"\n[EEG] EEG通道平均指标 ({eeg_channels_count}个通道):")
            final_eeg_key = max(eeg_avg_metrics.keys())
            final_eeg_metrics = eeg_avg_metrics[final_eeg_key]
            self.logger.info(f"  MSE: {final_eeg_metrics['MSE']:.6f}")
            self.logger.info(f"  MAE: {final_eeg_metrics['MAE']:.6f}")
            self.logger.info(f"  Pearson r: {final_eeg_metrics['Pearson_r']:.6f}")
            self.logger.info(f"  DTW: {final_eeg_metrics['DTW']:.6f}")
            self.logger.info(f"  Wasserstein: {final_eeg_metrics['Wasserstein']:.6f}")
            self.logger.info(f"  推理时间: {final_eeg_metrics['Inference_Time_ms']:.2f} ms")
            
            self.save_generation_metrics(eeg_avg_metrics, 'C_to_EEG_Average')
            self.generation_summary.add_generation_summary(self.algorithm, 'C_to_EEG_Average', final_eeg_metrics)
        
        # 记录并保存Eye平均指标
        if eye_avg_metrics:
            self.logger.info(f"\n[EYE] Eye通道平均指标 ({eye_channels_count}个通道):")
            final_eye_key = max(eye_avg_metrics.keys())
            final_eye_metrics = eye_avg_metrics[final_eye_key]
            self.logger.info(f"  MSE: {final_eye_metrics['MSE']:.6f}")
            self.logger.info(f"  MAE: {final_eye_metrics['MAE']:.6f}")
            self.logger.info(f"  Pearson r: {final_eye_metrics['Pearson_r']:.6f}")
            self.logger.info(f"  DTW: {final_eye_metrics['DTW']:.6f}")
            self.logger.info(f"  Wasserstein: {final_eye_metrics['Wasserstein']:.6f}")
            self.logger.info(f"  推理时间: {final_eye_metrics['Inference_Time_ms']:.2f} ms")
            
            self.save_generation_metrics(eye_avg_metrics, 'C_to_Eye_Average')
            self.generation_summary.add_generation_summary(self.algorithm, 'C_to_Eye_Average', final_eye_metrics)
        
        # 计算总体平均指标（EEG + Eye）
        if eeg_avg_metrics and eye_avg_metrics:
            self.logger.info(f"\n[ALL] 总体平均指标 ({eeg_channels_count}个EEG + {eye_channels_count}个Eye = {eeg_channels_count + eye_channels_count}个通道):")
            combined_avg = {}
            for metric_name in ['MSE', 'MAE', 'Pearson_r', 'DTW', 'Wasserstein', 'Inference_Time_ms']:
                eeg_val = final_eeg_metrics.get(metric_name, 0.0)
                eye_val = final_eye_metrics.get(metric_name, 0.0)
                # 按通道数量加权平均
                total_channels = eeg_channels_count + eye_channels_count
                combined_avg[metric_name] = (eeg_val * eeg_channels_count + eye_val * eye_channels_count) / total_channels
            
            self.logger.info(f"  MSE: {combined_avg['MSE']:.6f}")
            self.logger.info(f"  MAE: {combined_avg['MAE']:.6f}")
            self.logger.info(f"  Pearson r: {combined_avg['Pearson_r']:.6f}")
            self.logger.info(f"  DTW: {combined_avg['DTW']:.6f}")
            self.logger.info(f"  Wasserstein: {combined_avg['Wasserstein']:.6f}")
            self.logger.info(f"  推理时间: {combined_avg['Inference_Time_ms']:.2f} ms")
            
            # 保存总体平均指标
            combined_metrics = {max(eeg_avg_metrics.keys()): combined_avg}
            self.save_generation_metrics(combined_metrics, 'C_to_All_Average')
            self.generation_summary.add_generation_summary(self.algorithm, 'C_to_All_Average', combined_avg)
        elif eeg_avg_metrics:
            # 只有EEG通道
            self.logger.info(f"\n[EEG_ONLY] 仅EEG通道指标 ({eeg_channels_count}个通道):")
            self.save_generation_metrics(eeg_avg_metrics, 'C_to_EEG_Only')
            self.generation_summary.add_generation_summary(self.algorithm, 'C_to_EEG_Only', final_eeg_metrics)
        elif eye_avg_metrics:
            # 只有Eye通道
            self.logger.info(f"\n[EYE_ONLY] 仅Eye通道指标 ({eye_channels_count}个通道):")
            self.save_generation_metrics(eye_avg_metrics, 'C_to_Eye_Only')
            self.generation_summary.add_generation_summary(self.algorithm, 'C_to_Eye_Only', final_eye_metrics)
        
        self.logger.info("=" * 60)
        self.logger.info("平均指标计算和保存完成")
    
    def train_single_model_generation(self):
        """原有的单模型生成训练"""
        # 训练C→EEG模型（使用FM数据）
        self.logger.info("训练C→EEG生成模型...")
        c_to_eeg_metrics = {}
        # 固定100个epoch用于公平对比（禁用早停）
        # eeg_early_stopping = EarlyStopping(patience=15, min_delta=0.0001)
        
        for epoch in range(self.generation_epochs):
            self.logger.info(f"C→EEG Epoch {epoch}/{self.generation_epochs}")
            train_loss, train_metrics = self.train_generation_epoch('C_to_EEG', epoch)
            val_loss = self.validate_generation_epoch('C_to_EEG')
            self.logger.info(f"C→EEG Epoch {epoch}: Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            if train_metrics:
                self.log_generation_metrics(train_metrics, 'C_to_EEG', epoch)
                c_to_eeg_metrics[f"epoch_{epoch}"] = train_metrics
                self.generation_summary.add_result(self.algorithm, "EEG", f"epoch_{epoch}", train_metrics)
            
            # 早停检查（已禁用用于公平对比）
            # if eeg_early_stopping(val_loss, self.model):
            #     self.logger.info(f"C→EEG 早停于 epoch {epoch}")
            #     break
        
        # 保存C→EEG模型和指标
        self.save_generation_model('C_to_EEG')
        if c_to_eeg_metrics:
            self.save_generation_metrics(c_to_eeg_metrics, 'C_to_EEG')
            final_eeg_metrics = c_to_eeg_metrics[max(c_to_eeg_metrics.keys())]
            self.generation_summary.add_generation_summary(self.algorithm, 'C_to_EEG', final_eeg_metrics)
        
        # 训练C→Eye模型（使用OD数据）
        self.logger.info("训练C→Eye生成模型...")
        c_to_eye_metrics = {}
        # 固定100个epoch用于公平对比（禁用早停）
        # eye_early_stopping = EarlyStopping(patience=15, min_delta=0.0001)
        
        for epoch in range(self.generation_epochs):
            self.logger.info(f"C→Eye Epoch {epoch}/{self.generation_epochs}")
            train_loss, train_metrics = self.train_generation_epoch('C_to_Eye', epoch)
            val_loss = self.validate_generation_epoch('C_to_Eye')
            self.logger.info(f"C→Eye Epoch {epoch}: Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            if train_metrics:
                self.log_generation_metrics(train_metrics, 'C_to_Eye', epoch)
                c_to_eye_metrics[f"epoch_{epoch}"] = train_metrics
                self.generation_summary.add_result(self.algorithm, "Eye", f"epoch_{epoch}", train_metrics)
            
            # 早停检查（已禁用用于公平对比）
            # if eye_early_stopping(val_loss, self.model):
            #     self.logger.info(f"C→Eye 早停于 epoch {epoch}")
            #     break
        
        # 保存C→Eye模型和指标
        self.save_generation_model('C_to_Eye')
        if c_to_eye_metrics:
            self.save_generation_metrics(c_to_eye_metrics, 'C_to_Eye')
            final_eye_metrics = c_to_eye_metrics[max(c_to_eye_metrics.keys())]
            self.generation_summary.add_generation_summary(self.algorithm, 'C_to_Eye', final_eye_metrics)
        
        # 完成生成模型总结
        self.generation_summary.finalize()
        self.logger.info(f"生成模型总结已保存到: {self.generation_summary.filename}")
    
    def save_generation_model(self, task_name: str):
        """保存生成模型"""
        os.makedirs(f"checkpoints/{self.algorithm}", exist_ok=True)
        model_path = f"checkpoints/{self.algorithm}/{task_name}_generator.pth"
        
        if hasattr(self.model, 'eeg_generators'):
            # 多通道模型的保存逻辑已在save_channel_model中处理
            self.logger.info(f"多通道模型已通过save_channel_model保存")
        else:
            # 单模型保存
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'task_name': task_name,
                'algorithm': self.algorithm
            }, model_path)
            self.logger.info(f"生成模型 {task_name} 已保存到: {model_path}")

    def _get_generated_output(self, common_features, task_name):
        """获取生成输出的辅助方法"""
        # 模型期望输入格式是[batch, seq_len, features]，不需要transpose
        if hasattr(self.model, 'channel_models'):
            # 这是multi_itransformer模型，需要转换channel_name
            channel_name = self._get_channel_name_from_task(task_name)
            gen_outputs = self.model(common_features, channel_name)
        else:
            # 其他模型直接使用task_name
            gen_outputs = self.model(common_features, task_name)
        
        if isinstance(gen_outputs, dict) and 'generated' in gen_outputs:
            return gen_outputs['generated']
        elif isinstance(gen_outputs, torch.Tensor):
            return gen_outputs
        else:
            raise ValueError(f"无效的生成输出格式: {type(gen_outputs)}")
  

    def load_multi_channel_generation_models(self):
        """加载多通道生成模型"""
        self.logger.info("加载多通道生成模型...")
        
        # 加载所有EEG通道模型（使用真实特征名）
        eeg_features = ['alpha_tp9']
        for i, feature_name in enumerate(eeg_features, 1):
            # 尝试加载新格式（真实特征名）
            new_channel_name = f'C_to_{feature_name}'
            new_gen_path = f'checkpoints/{self.algorithm}/{new_channel_name}_generator.pth'
            new_disc_path = f'checkpoints/{self.algorithm}/{new_channel_name}_discriminator.pth'
            gen_path, disc_path = new_gen_path, new_disc_path
            channel_name = new_channel_name
            
            # 加载生成器和判别器
            gen_state = torch.load(gen_path, map_location=self.device)
            disc_state = torch.load(disc_path, map_location=self.device)
            
            # 根据模型架构加载
            if hasattr(self.model, 'eeg_generators'):
                # 使用真实特征名作为键
                if feature_name in self.model.eeg_generators:
                    self.model.eeg_generators[feature_name].load_state_dict(gen_state['generator'])
                    self.model.eeg_discriminators[feature_name].load_state_dict(disc_state['discriminator'])
                else:
                    # 兼容旧格式（索引方式）
                    if hasattr(self.model.eeg_generators, '__getitem__') and len(self.model.eeg_generators) > i-1:
                        self.model.eeg_generators[i-1].load_state_dict(gen_state['generator'])
                        self.model.eeg_discriminators[i-1].load_state_dict(disc_state['discriminator'])
            
            self.logger.info(f"[OK] 已加载 {channel_name} 模型")
        
        # 加载所有Eye通道模型（使用真实特征名）
        eye_features = [ 'distance_to_eye_center']
        for i, feature_name in enumerate(eye_features, 1):
            # 尝试加载新格式（真实特征名）
            new_channel_name = f'C_to_{feature_name}'
            new_gen_path = f'checkpoints/{self.algorithm}/{new_channel_name}_generator.pth'
            new_disc_path = f'checkpoints/{self.algorithm}/{new_channel_name}_discriminator.pth'
            
            # 如果新格式不存在，尝试旧格式
            if not os.path.exists(new_gen_path):
                old_channel_name = f'C_to_Eye_{i}'
                old_gen_path = f'checkpoints/{self.algorithm}/{old_channel_name}_generator.pth'
                old_disc_path = f'checkpoints/{self.algorithm}/{old_channel_name}_discriminator.pth'
                
                if os.path.exists(old_gen_path):
                    gen_path, disc_path = old_gen_path, old_disc_path
                    channel_name = old_channel_name
                else:
                    self.logger.error(f"[ERROR] 多通道生成模型不存在: {new_gen_path} 或 {old_gen_path}")
                    return False
            else:
                gen_path, disc_path = new_gen_path, new_disc_path
                channel_name = new_channel_name
            
            # 加载生成器和判别器
            gen_state = torch.load(gen_path, map_location=self.device)
            disc_state = torch.load(disc_path, map_location=self.device)
            
            # 根据模型架构加载
            if hasattr(self.model, 'eye_generators'):
                # 使用真实特征名作为键
                if feature_name in self.model.eye_generators:
                    self.model.eye_generators[feature_name].load_state_dict(gen_state['generator'])
                    self.model.eye_discriminators[feature_name].load_state_dict(disc_state['discriminator'])
                else:
                    # 兼容旧格式（索引方式）
                    if hasattr(self.model.eye_generators, '__getitem__') and len(self.model.eye_generators) > i-1:
                        self.model.eye_generators[i-1].load_state_dict(gen_state['generator'])
                        self.model.eye_discriminators[i-1].load_state_dict(disc_state['discriminator'])
            
            self.logger.info(f"[OK] 已加载 {channel_name} 模型")
        
        self.model.eval()
        self.logger.info("多通道生成模型加载完成")
        return True
    
    def create_classifier(self, algorithm, input_channels=15, num_classes=2):
        """创建分类器"""
        try:
            if algorithm == 'mlp':
                return MLPClassifier(input_channels=input_channels, num_classes=num_classes)
            elif algorithm == 'cnn':
                return CNNClassifier(input_channels=input_channels, num_classes=num_classes)
            elif algorithm == 'transformer':
                return TransformerClassifier(input_channels=input_channels, num_classes=num_classes)
            elif algorithm == 'lstm':
                return LSTMClassifier(input_channels=input_channels, num_classes=num_classes)
            else:
                self.logger.warning(f"未知算法: {algorithm}")
                return None
        except Exception as e:
            self.logger.warning(f"创建{algorithm}分类器失败: {e}")
            return None


class MLPClassifier(nn.Module):
    def __init__(self, input_channels=15, num_classes=2, seq_len=320):
        super().__init__()
        self.flatten_size = seq_len * input_channels
        self.classifier = nn.Sequential(
            nn.Linear(self.flatten_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)  # 二分类输出
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: [B, T, C]
        B, T, C = x.shape
        x = x.view(B, -1)  # [B, T*C]
        logits = self.classifier(x)
        return self.sigmoid(logits)  # 返回概率值


class CNNClassifier(nn.Module):
    def __init__(self, input_channels=15, num_classes=2):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)  # 二分类输出
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: [B, T, C] -> [B, C, T]
        x = x.transpose(1, 2)
        x = self.conv_layers(x)  # [B, 64, 1]
        x = x.squeeze(-1)  # [B, 64]
        logits = self.classifier(x)
        return self.sigmoid(logits)


class TransformerClassifier(nn.Module):
    def __init__(self, input_channels=15, num_classes=2, d_model=128, nhead=8, num_layers=3):
        super().__init__()
        self.input_projection = nn.Linear(input_channels, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        # x: [B, T, C]
        x = self.input_projection(x)  # [B, T, d_model]
        x = self.transformer(x)  # [B, T, d_model]
        x = x.mean(dim=1)  # [B, d_model] 全局平均池化
        return self.classifier(x)


class LSTMClassifier(nn.Module):
    def __init__(self, input_channels=15, num_classes=2, hidden_size=64, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 1)  # 二分类输出
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: [B, T, C]
        # LSTM forward
        lstm_out, _ = self.lstm(x)
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]  # [B, hidden_size]
        logits = self.classifier(last_output)
        return self.sigmoid(logits)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # 使用最后一个时间步的输出
        # h_n: [num_layers * num_directions, batch, hidden_size]
        # 取最后一层的前向和后向隐藏状态
        forward_hidden = h_n[-2, :, :]  # 前向
        backward_hidden = h_n[-1, :, :] # 后向
        
        # 拼接双向LSTM的输出
        final_hidden = torch.cat([forward_hidden, backward_hidden], dim=1)  # [B, hidden_size*2]
        
        # 分类
        output = self.classifier(final_hidden)
        return output


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """主函数 - 支持训练和测试模式"""
    parser = argparse.ArgumentParser(description='分离式训练/测试脚本')
    parser.add_argument('--config', type=str, default='config_multi_channel.yaml', help='配置文件路径')
    parser.add_argument('--algorithm', type=str, default='multi_rgan', 
                        choices=[
                            'multi_itransformer', 'multi_timemixer', 'multi_rgan', 'multi_tsautoencoder'
                        ], 
                        help='多通道算法选择')
    parser.add_argument('--num_epochs', type=int, default=None, help='总训练轮数')
    parser.add_argument('--generation_epochs', type=int, default=None, help='生成模型训练轮数')
    parser.add_argument('--mode', type=str, default=None, 
                        choices=['train', 'test', 'train_and_test'],
                        help='运行模式（如果不指定，则使用配置文件中的设置）')

    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 如果命令行指定了模式，则覆盖配置文件
    if args.mode is not None:
        config['run_mode'] = args.mode
    
    # 获取运行模式
    run_mode = config.get('run_mode', 'train')
    
    # 覆盖训练轮数
    if args.num_epochs is not None:
        config['num_epochs'] = args.num_epochs
    if args.generation_epochs is not None:
        config['generation_epochs'] = args.generation_epochs
    
    print(f"运行模式: {run_mode}")
    print(f"算法: {args.algorithm}")
    print("数据集: FM, OD")
    
    # 根据算法选择配置
    if args.algorithm.startswith('multi_'):
        if os.path.exists('config_multi_channel.yaml'):
            config = load_config('config_multi_channel.yaml')
            # 重新应用命令行模式覆盖
            if args.mode is not None:
                config['run_mode'] = args.mode
                run_mode = args.mode
            print("使用多通道配置文件: config_multi_channel.yaml")
        else:
            print("多通道配置文件不存在，使用默认配置并设置多通道参数")
            setup_multi_channel_config(config, args.algorithm)
    else:
        print(f"使用标准配置文件: {args.config} (单模型模式)")
    
    try:
        trainer = SeparatedTrainer(config, args.algorithm)
        
        if run_mode == 'train':
            config['phase'] = 'generation'
            print("开始训练生成模型...")
            trainer.train_generation_models()
            print("生成模型训练完成")
            
        elif run_mode == 'test':
            print("开始测试模式...")
            trainer.test_models()
            print("测试完成")
            
        elif run_mode == 'train_and_test':
            # 先训练
            config['phase'] = 'generation'
            print("开始训练生成模型...")
            trainer.train_generation_models()
            print("生成模型训练完成")
            
            # 再测试
            print("开始测试模式...")
            trainer.test_models()
            print("测试完成")
            
    except Exception as e:
        print(f"错误: 算法 {args.algorithm} 运行失败: {str(e)}")
        raise


def setup_multi_channel_config(config: dict, algorithm: str):
    """设置多通道配置"""
    config['algorithm'] = algorithm
    config['multi_channel'] = True
    if 'multi_rgan' not in config:
        config['multi_rgan'] = {
            'eeg_channels': 5,
            'eye_channels': 3,
            'common_features': 7,
            'hidden_dim': 128,
            'num_layers': 3,
            'dropout': 0.1,
            'seq_len': 320,
            'lr_generator': 0.0002,
            'lr_discriminator': 0.0002,
            'beta1': 0.5,
            'beta2': 0.999,
            'epochs_per_channel': 50,
            'eeg_channels': {f'EEG_{i}': {'target_column': i-1} for i in range(1, 6)},
            'eye_channels': {f'Eye_{i}': {'target_column': i-1} for i in range(1, 4)}
        }


if __name__ == "__main__":
    main()
