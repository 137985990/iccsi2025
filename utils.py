"""
统一工具模块 - 支持日志、配置管理等功能
完整保留所有原始工具函数
"""
import os
import yaml
import json
import logging
import torch
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns


def setup_logging(log_dir: str, experiment_name: Optional[str] = None) -> logging.Logger:
    """设置日志系统"""
    if experiment_name is None:
        experiment_name = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 创建日志目录
    os.makedirs(log_dir, exist_ok=True)
    
    # 配置日志
    log_file = os.path.join(log_dir, f'{experiment_name}.log')
    
    # 设置 StreamHandler 使用 utf-8 编码，防止中文输出报错
    stream_handler = logging.StreamHandler()
    try:
        stream_handler.stream.reconfigure(encoding='utf-8')
    except Exception:
        pass  # 兼容旧 Python 版本
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            stream_handler
        ]
    )
    
    logger = logging.getLogger(experiment_name)
    logger.info(f"日志系统初始化完成，日志文件: {log_file}")
    
    return logger


def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        if config_path.endswith('.yaml') or config_path.endswith('.yml'):
            config = yaml.safe_load(f)
        elif config_path.endswith('.json'):
            config = json.load(f)
        else:
            raise ValueError(f"不支持的配置文件格式: {config_path}")
    
    return config


def save_config(config: Dict[str, Any], save_path: str):
    """保存配置文件"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        if save_path.endswith('.yaml') or save_path.endswith('.yml'):
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        elif save_path.endswith('.json'):
            json.dump(config, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"不支持的配置文件格式: {save_path}")


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """计算模型参数数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def set_random_seed(seed: int = 42):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_experiment_dir(base_dir: str, experiment_name: Optional[str] = None) -> str:
    """创建实验目录"""
    if experiment_name is None:
        experiment_name = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    exp_dir = os.path.join(base_dir, experiment_name)
    
    # 创建子目录
    subdirs = ['checkpoints', 'logs', 'outputs', 'configs', 'evaluations']
    for subdir in subdirs:
        os.makedirs(os.path.join(exp_dir, subdir), exist_ok=True)
    
    return exp_dir


def save_metrics(metrics: Dict[str, Any], save_path: str):
    """保存指标到文件"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)


def load_metrics(load_path: str) -> Dict[str, Any]:
    """从文件加载指标"""
    with open(load_path, 'r', encoding='utf-8') as f:
        metrics = json.load(f)
    return metrics


def plot_training_curves(train_losses: List[float], val_losses: List[float], 
                        train_accs: List[float], val_accs: List[float],
                        save_path: Optional[str] = None):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 损失曲线
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='训练损失')
    ax1.plot(epochs, val_losses, 'r-', label='验证损失')
    ax1.set_title('训练和验证损失')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # 准确率曲线
    ax2.plot(epochs, train_accs, 'b-', label='训练准确率')
    ax2.plot(epochs, val_accs, 'r-', label='验证准确率')
    ax2.set_title('训练和验证准确率')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         class_names: Optional[List[str]] = None,
                         save_path: Optional[str] = None):
    """绘制混淆矩阵"""
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names or [str(i) for i in range(len(cm))],
                yticklabels=class_names or [str(i) for i in range(len(cm))])
    plt.title('混淆矩阵')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                   y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """计算各种评估指标"""
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                                f1_score, roc_auc_score, classification_report)
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'f1': f1_score(y_true, y_pred, average='weighted')
    }
    
    # 如果有概率预测，计算AUC
    if y_prob is not None:
        try:
            if len(np.unique(y_true)) == 2:  # 二分类
                metrics['auc'] = roc_auc_score(y_true, y_prob[:, 1])
            else:  # 多分类
                metrics['auc'] = roc_auc_score(y_true, y_prob, multi_class='ovr')
        except:
            pass
    
    return metrics


def save_predictions(y_true: np.ndarray, y_pred: np.ndarray, 
                    y_prob: Optional[np.ndarray] = None,
                    sample_ids: Optional[List] = None,
                    save_path: Optional[str] = None) -> pd.DataFrame:
    """保存预测结果"""
    df_data = {
        'true_label': y_true,
        'pred_label': y_pred
    }
    
    if sample_ids is not None:
        df_data['sample_id'] = sample_ids
    
    if y_prob is not None:
        for i in range(y_prob.shape[1]):
            df_data[f'prob_class_{i}'] = y_prob[:, i]
    
    df = pd.DataFrame(df_data)
    
    if save_path:
        df.to_csv(save_path, index=False)
    
    return df


def format_time(seconds: float) -> str:
    """格式化时间显示"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    else:
        return f"{minutes:02d}:{seconds:02d}"


def get_device_info() -> Dict[str, Any]:
    """获取设备信息"""
    device_info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0
    }
    
    if torch.cuda.is_available():
        device_info['devices'] = []
        for i in range(torch.cuda.device_count()):
            device_props = torch.cuda.get_device_properties(i)
            device_info['devices'].append({
                'id': i,
                'name': device_props.name,
                'memory_total': device_props.total_memory,
                'memory_free': torch.cuda.get_device_properties(i).total_memory - torch.cuda.memory_reserved(i)
            })
    
    return device_info


def print_model_summary(model: torch.nn.Module, input_size: Optional[Tuple] = None):
    """打印模型摘要"""
    # 修复torchsummary导入问题
    try:
        from torchsummary import summary
        if input_size:
            summary(model, input_size)
    except ImportError:
        print("torchsummary未安装，跳过模型结构显示")
    
    # 参数统计
    param_stats = count_parameters(model)
    print(f"\n模型参数统计:")
    print(f"  总参数数: {param_stats['total']:,}")
    print(f"  可训练参数: {param_stats['trainable']:,}")
    print(f"  固定参数: {param_stats['non_trainable']:,}")


def create_comparison_report(results: Dict[str, Dict[str, Any]], 
                           save_path: Optional[str] = None) -> pd.DataFrame:
    """创建算法对比报告"""
    # 准备数据
    report_data = []
    for algorithm, metrics in results.items():
        row = {'Algorithm': algorithm}
        row.update(metrics)
        report_data.append(row)
    
    df = pd.DataFrame(report_data)
    
    # 按准确率排序
    if 'accuracy' in df.columns:
        df = df.sort_values('accuracy', ascending=False)
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"对比报告已保存到: {save_path}")
    
    return df


def analyze_feature_importance(model: torch.nn.Module, data_loader, 
                              feature_names: Optional[List[str]] = None) -> Dict[str, float]:
    """分析特征重要性（基于梯度）"""
    model.eval()
    feature_importance = {}
    
    for batch_idx, batch in enumerate(data_loader):
        if batch_idx >= 10:  # 只分析前10个batch
            break
            
        features = batch['features']
        features.requires_grad_(True)
        
        outputs = model(features)
        if isinstance(outputs, dict):
            if 'classification' in outputs:
                loss = outputs['classification'].sum()
            else:
                loss = list(outputs.values())[0].sum()
        else:
            loss = outputs.sum()
        
        loss.backward()
        
        # 计算梯度重要性
        grad_importance = features.grad.abs().mean(dim=(0, 1)).cpu().numpy()
        
        for i, importance in enumerate(grad_importance):
            feature_name = feature_names[i] if feature_names else f'feature_{i}'
            if feature_name not in feature_importance:
                feature_importance[feature_name] = 0
            feature_importance[feature_name] += importance
    
    # 归一化
    total_importance = sum(feature_importance.values())
    for key in feature_importance:
        feature_importance[key] /= total_importance
    
    return feature_importance


def visualize_attention_weights(attention_weights: torch.Tensor, 
                               save_path: Optional[str] = None,
                               title: str = "注意力权重可视化"):
    """可视化注意力权重"""
    if attention_weights.dim() > 2:
        attention_weights = attention_weights.mean(dim=0)  # 平均多头
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(attention_weights.cpu().numpy(), cmap='Blues', cbar=True)
    plt.title(title)
    plt.xlabel('Key Position')
    plt.ylabel('Query Position')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience: int = 50, min_delta: float = 0.0, 
                 mode: str = 'min', restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
        if mode == 'min':
            self.is_better = lambda current, best: current < best - min_delta
        else:
            self.is_better = lambda current, best: current > best + min_delta
    
    def __call__(self, score: float, model: torch.nn.Module) -> bool:
        if self.best_score is None:
            self.best_score = score
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights and self.best_weights:
                    model.load_state_dict(self.best_weights)
                return True
            return False
