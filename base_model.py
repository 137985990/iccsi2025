"""
算法基类接口 - 统一TimeMixer和iTransformer的接口
"""
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import logging

class BaseTimeSeriesModel(ABC, nn.Module):
    """
    时间序列算法基类
    提供统一的接口供TimeMixer和iTransformer实现
    """
    
    def __init__(self, config: Dict[str, Any], algorithm_name: str):
        super(BaseTimeSeriesModel, self).__init__()
        self.config = config
        self.algorithm_name = algorithm_name
        self.logger = logging.getLogger(f"{algorithm_name}_model")
        
        # 通用配置
        self.seq_len = config.get('window_size', 320)
        self.pred_len = config.get('window_size', 320)
        self.dropout = config.get(algorithm_name, {}).get('dropout', 0.1)
        
        # 数据集配置
        self.dataset_configs = config.get(algorithm_name, {}).get('datasets', {})
        
    @abstractmethod
    def forward(self, x: torch.Tensor, dataset_name: Optional[str] = None, **kwargs) -> torch.Tensor:
        """
        模型前向传播
        
        Args:
            x: 输入张量 [batch, seq_len, channels]
            dataset_name: 数据集名称用于获取对应配置
            **kwargs: 其他参数
            
        Returns:
            输出张量 [batch, pred_len, channels]
        """
        pass
    
    @abstractmethod
    def get_generation_output(self, x: torch.Tensor, dataset_name: str) -> torch.Tensor:
        """
        获取生成任务的输出
        
        Args:
            x: 输入张量
            dataset_name: 数据集名称
            
        Returns:
            生成的特征张量
        """
        pass
    
    @abstractmethod  
    def get_classification_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取分类任务的特征
        
        Args:
            x: 输入张量
            
        Returns:
            分类特征张量
        """
        pass
        
    def get_dataset_config(self, dataset_name: str) -> Dict[str, Any]:
        """
        获取指定数据集的配置
        
        Args:
            dataset_name: 数据集名称 (FM/OD)
            
        Returns:
            数据集配置字典
        """
        return self.dataset_configs.get(dataset_name, {})
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            包含模型参数数量等信息的字典
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'algorithm': self.algorithm_name,
            'total_params': total_params,
            'trainable_params': trainable_params,
            'seq_len': self.seq_len,
            'pred_len': self.pred_len
        }
    
    def save_model(self, path: str, additional_info: Optional[Dict[str, Any]] = None):
        """
        保存模型
        
        Args:
            path: 保存路径
            additional_info: 额外信息
        """
        save_dict = {
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'algorithm': self.algorithm_name,
            'model_info': self.get_model_info()
        }
        
        if additional_info:
            save_dict.update(additional_info)
            
        torch.save(save_dict, path)
        self.logger.info(f"模型已保存到: {path}")
    
    def load_model(self, path: str) -> Dict[str, Any]:
        """
        加载模型
        
        Args:
            path: 模型路径
            
        Returns:
            加载的额外信息
        """
        checkpoint = torch.load(path, map_location='cpu')
        self.load_state_dict(checkpoint['model_state_dict'])
        self.logger.info(f"模型已从 {path} 加载")
        
        return {
            'config': checkpoint.get('config'),
            'model_info': checkpoint.get('model_info'),
            'additional_info': {k: v for k, v in checkpoint.items() 
                              if k not in ['model_state_dict', 'config', 'algorithm', 'model_info']}
        }


class ModelFactory:
    """
    模型工厂类 - 根据配置创建对应的算法模型
    """
    
    @staticmethod
    def create_model(config: Dict[str, Any], algorithm: Optional[str] = None) -> BaseTimeSeriesModel:
        """
        创建模型实例
        
        Args:
            config: 配置字典
            algorithm: 算法名称，如果None则从config中获取
            
        Returns:
            模型实例
        """
        if algorithm is None:
            algorithm = config.get('algorithm', 'itransformer')
        
        algorithm = algorithm.lower()
        
        if algorithm == 'timemixer':
            from algorithms.timemixer_simplified import TimeMixerModel
            return TimeMixerModel(config)
        elif algorithm == 'itransformer':
            from algorithms.itransformer_model import iTransformerModel
            return iTransformerModel(config)
        elif algorithm == 'rgan':
            from algorithms.rgan import RGANModel
            return RGANModel(config)
        elif algorithm == 'tsautoencoder':
            from algorithms.tsautoencoder import TSAutoEncoderModel
            return TSAutoEncoderModel(config)
        else:
            raise ValueError(f"不支持的算法: {algorithm}")
    
    @staticmethod
    def get_supported_algorithms() -> list:
        """
        获取支持的算法列表
        
        Returns:
            算法名称列表
        """
        return ['timemixer', 'itransformer', 'rgan', 'tsautoencoder']


def create_multi_modal_system(config: Dict[str, Any], algorithm: Optional[str] = None):
    """
    创建多模态系统
    
    Args:
        config: 配置
        algorithm: 算法名称
        
    Returns:
        MultiModalSystem实例
    """
    from unified_model import MultiModalSystem
    
    # 创建基础模型
    base_model = ModelFactory.create_model(config, algorithm)
    
    # 创建多模态系统
    return MultiModalSystem(base_model, config)
