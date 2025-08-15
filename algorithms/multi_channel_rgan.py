#!/usr/bin/env python3
"""
多模型RGAN实现 - 为每个EEG通道训练独立的生成器
每个EEG通道使用独立的生成器：C→EEG_1, C→EEG_2, ..., C→EEG_5
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional
import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_model import BaseTimeSeriesModel


class SingleChannelRGANGenerator(nn.Module):
    """单通道RGAN生成器 - 7→1维，专门预测一个EEG通道"""
    
    def __init__(self, 
                 input_dim: int = 7,
                 hidden_dim: int = 128,
                 num_layers: int = 2,
                 seq_len: int = 320,
                 dropout: float = 0.3,
                 channel_name: str = "EEG_1"):
        super(SingleChannelRGANGenerator, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = 1  # 单通道输出
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.channel_name = channel_name
        
        # 噪声维度
        self.noise_dim = 10
        
        # 输入投影层
        self.input_projection = nn.Linear(input_dim + self.noise_dim, hidden_dim)
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # 输出投影层 - 专门为单通道优化
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 4, 1),  # 输出单个通道
            nn.Tanh()  # 生成标准化后的数据
        )
        
    def forward(self, condition_sequence, noise=None):
        """
        Args:
            condition_sequence: [B, T, 7] 条件序列（公共特征C）
            noise: [B, T, noise_dim] 噪声序列
        Returns:
            generated_channel: [B, T, 1] 生成的单通道序列
        """
        batch_size, seq_len, _ = condition_sequence.shape
        
        # 生成噪声
        if noise is None:
            noise = torch.randn(batch_size, seq_len, self.noise_dim, 
                              device=condition_sequence.device)
        
        # 拼接条件和噪声
        combined_input = torch.cat([condition_sequence, noise], dim=-1)
        
        # 输入投影
        projected_input = self.input_projection(combined_input)
        
        # LSTM处理
        lstm_out, _ = self.lstm(projected_input)
        
        # 输出投影
        generated_channel = self.output_projection(lstm_out)  # [B, T, 1]
        
        return generated_channel


class SingleChannelRGANDiscriminator(nn.Module):
    """单通道RGAN判别器 - 判断单个EEG通道的真假"""
    
    def __init__(self,
                 hidden_dim: int = 128,
                 num_layers: int = 2,
                 dropout: float = 0.3,
                 channel_name: str = "EEG_1"):
        super(SingleChannelRGANDiscriminator, self).__init__()
        
        self.input_dim = 1  # 单通道输入
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.channel_name = channel_name
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=1,  # 单通道输入
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # 分类层 - 为单通道优化
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )
        
    def forward(self, sequence):
        """
        Args:
            sequence: [B, T, 1] 单通道输入序列
        Returns:
            prediction: [B, 1] 真假判断概率
        """
        # LSTM处理
        lstm_out, (h_n, c_n) = self.lstm(sequence)
        
        # 使用最后一个时间步的输出
        last_output = lstm_out[:, -1, :]  # [B, hidden_dim*2]
        
        # 分类
        prediction = self.classifier(last_output)  # [B, 1]
        
        return prediction


class MultiChannelRGANModel(BaseTimeSeriesModel):
    """多通道RGAN模型 - 每个EEG通道使用独立的生成器和判别器"""
    
    def __init__(self, config: Dict[str, Any]):
        super(MultiChannelRGANModel, self).__init__(config, 'multi_rgan')
        
        self.config = config
        self.mode = 'generation'
        
        # 使用真实特征名
        self.eeg_channels = ['alpha_tp9']
        self.eye_channels = ['distance_to_eye_center']
        
        # 为每个EEG通道创建独立的生成器和判别器
        self.eeg_generators = nn.ModuleDict()
        self.eeg_discriminators = nn.ModuleDict()
        
        for channel in self.eeg_channels:
            self.eeg_generators[channel] = SingleChannelRGANGenerator(
                input_dim=7, 
                hidden_dim=config.get('rgan_hidden_dim', 128),
                num_layers=config.get('rgan_num_layers', 2),
                channel_name=channel
            )
            self.eeg_discriminators[channel] = SingleChannelRGANDiscriminator(
                hidden_dim=config.get('rgan_hidden_dim', 128),
                num_layers=config.get('rgan_num_layers', 2),
                channel_name=channel
            )
        
        # 为每个Eye通道创建独立的生成器和判别器
        self.eye_generators = nn.ModuleDict()
        self.eye_discriminators = nn.ModuleDict()
        
        for channel in self.eye_channels:
            self.eye_generators[channel] = SingleChannelRGANGenerator(
                input_dim=7,
                hidden_dim=config.get('rgan_hidden_dim', 128),
                num_layers=config.get('rgan_num_layers', 2),
                channel_name=channel
            )
            self.eye_discriminators[channel] = SingleChannelRGANDiscriminator(
                hidden_dim=config.get('rgan_hidden_dim', 128),
                num_layers=config.get('rgan_num_layers', 2),
                channel_name=channel
            )
        
        # 任务映射 - 使用真实特征名
        self.task_channel_mapping = {
            'C_to_alpha_tp9': 'alpha_tp9',
            'C_to_distance_to_eye_center': 'distance_to_eye_center',

        }
        
        
    def set_mode(self, mode: str):
        """设置模型模式"""
        self.mode = mode
        
    def forward(self, x, task_name=None):
        """前向传播"""
        if self.mode == 'generation':
            return self._forward_generation(x, task_name)
        else:
            raise ValueError(f"未知模式: {self.mode}")
    
    def get_generation_output(self, x: torch.Tensor, task_name: str) -> torch.Tensor:
        """获取生成任务的输出"""
        self.set_mode('generation')
        result = self._forward_generation(x, task_name)
        return result['generated']
    
    def get_classification_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取分类任务的特征
        
        Args:
            x: 输入张量 [batch, seq_len, channels]
            
        Returns:
            分类特征张量 [batch, seq_len, channels]
        """
        # RGAN模型直接返回输入特征用于分类
        # 在实际分类时，会通过enhance_features_for_classification方法使用生成的特征
        return x
    
    
    def _forward_generation(self, x, task_name):
        """生成模式的前向传播"""
        if task_name not in self.task_channel_mapping:
            raise ValueError(f"未知任务: {task_name}")
        
        channel_name = self.task_channel_mapping[task_name]
        
        # 选择对应的生成器
        if channel_name in self.eeg_generators:
            generator = self.eeg_generators[channel_name]
        elif channel_name in self.eye_generators:
            generator = self.eye_generators[channel_name]
        else:
            raise ValueError(f"未知通道: {channel_name}")
        
        # 生成单通道数据
        generated = generator(x)  # [B, T, 1]
        
        return {
            'generated': generated,
            'task_name': task_name,
            'channel_name': channel_name
        }
    
    def generate_all_eeg_channels(self, x):
        """生成所有EEG通道的数据"""
        eeg_outputs = []
        for channel in self.eeg_channels:
            generator = self.eeg_generators[channel]
            channel_output = generator(x)  # [B, T, 1]
            eeg_outputs.append(channel_output)
        
        # 拼接所有通道
        all_eeg = torch.cat(eeg_outputs, dim=-1)  # [B, T, 5]
        return all_eeg
    
    def generate_all_eye_channels(self, x):
        """生成所有Eye通道的数据"""
        eye_outputs = []
        for channel in self.eye_channels:
            generator = self.eye_generators[channel]
            channel_output = generator(x)  # [B, T, 1]
            eye_outputs.append(channel_output)
        
        # 拼接所有通道
        all_eye = torch.cat(eye_outputs, dim=-1)  # [B, T, 3]
        return all_eye
    
    def _forward_classification(self, x):
        """分类模式的前向传播"""
        lstm_layer = self.classifier[0]
        lstm_out, (h_n, c_n) = lstm_layer(x)
        
        last_output = lstm_out[:, -1, :]
        classification_output = self.classification_head(last_output)
        
        return {
            'classification': classification_output
        }
    
    def generate_discriminator_loss(self, real_data, fake_data, task_name):
        """计算判别器损失"""
        channel_name = self.task_channel_mapping[task_name]
        
        if channel_name in self.eeg_discriminators:
            discriminator = self.eeg_discriminators[channel_name]
        elif channel_name in self.eye_discriminators:
            discriminator = self.eye_discriminators[channel_name]
        else:
            raise ValueError(f"未知通道: {channel_name}")
        
        # 真实数据
        real_pred = discriminator(real_data)
        real_loss = F.binary_cross_entropy(real_pred, torch.ones_like(real_pred))
        
        # 假数据
        fake_pred = discriminator(fake_data.detach())
        fake_loss = F.binary_cross_entropy(fake_pred, torch.zeros_like(fake_pred))
        
        return real_loss + fake_loss
    
    def generate_generator_loss(self, fake_data, task_name):
        """计算生成器损失"""
        channel_name = self.task_channel_mapping[task_name]
        
        if channel_name in self.eeg_discriminators:
            discriminator = self.eeg_discriminators[channel_name]
        elif channel_name in self.eye_discriminators:
            discriminator = self.eye_discriminators[channel_name]
        else:
            raise ValueError(f"未知通道: {channel_name}")
        
        fake_pred = discriminator(fake_data)
        generator_loss = F.binary_cross_entropy(fake_pred, torch.ones_like(fake_pred))
        
        return generator_loss
    
    def get_model_info(self):
        """获取模型信息"""
        info = super().get_model_info()
        
        # 计算每种生成器的参数
        eeg_gen_params = sum(p.numel() for p in self.eeg_generators['EEG_1'].parameters())
        eye_gen_params = sum(p.numel() for p in self.eye_generators['Eye_1'].parameters())
        
        info.update({
            'total_eeg_generators': len(self.eeg_generators),
            'total_eye_generators': len(self.eye_generators),
            'params_per_eeg_generator': eeg_gen_params,
            'params_per_eye_generator': eye_gen_params,
            'total_generator_params': eeg_gen_params * 5 + eye_gen_params * 3
        })
        
        return info


def create_multi_channel_rgan_model(config: Dict[str, Any]) -> MultiChannelRGANModel:
    """创建多通道RGAN模型"""
    return MultiChannelRGANModel(config)


if __name__ == "__main__":
    # 测试多通道RGAN模型
    config = {
        'rgan_hidden_dim': 128,
        'rgan_num_layers': 2
    }
    
    model = create_multi_channel_rgan_model(config)
    
    print("=== 多通道RGAN模型测试 ===")
    
    # 测试单个EEG通道生成
    model.set_mode('generation')
    test_input = torch.randn(4, 320, 7)
    
    for i in range(1, 6):
        task_name = f'C_to_EEG_{i}'
        output = model(test_input, task_name)
        print(f"任务 {task_name}: 输入{test_input.shape} -> 输出{output['generated'].shape}")
    
    # 测试生成所有EEG通道
    all_eeg = model.generate_all_eeg_channels(test_input)
    print(f"所有EEG通道: 输入{test_input.shape} -> 输出{all_eeg.shape}")
    
    # 测试生成所有Eye通道
    all_eye = model.generate_all_eye_channels(test_input)
    print(f"所有Eye通道: 输入{test_input.shape} -> 输出{all_eye.shape}")
    
    # 测试分类模式
    model.set_mode('classification')
    test_full_input = torch.randn(4, 320, 15)
    cls_output = model(test_full_input)
    print(f"分类测试: 输入{test_full_input.shape} -> 输出{cls_output['classification'].shape}")
    
    # 显示模型信息
    info = model.get_model_info()
    print(f"\n=== 模型信息 ===")
    for key, value in info.items():
        print(f"{key}: {value}")
    
    print("多通道RGAN模型测试完成！")


def create_multi_channel_algorithm_model(config: Dict[str, Any], algorithm: str) -> MultiChannelRGANModel:
    """
    为任何算法创建多通道模型
    支持的算法: itransformer, timemixer, rgan, tsautoencoder
    """
    print(f"创建多通道 {algorithm.upper()} 模型...")
    
    # 使用统一的多通道RGAN架构，但可以根据算法调整参数
    multi_rgan_config = config.get('multi_rgan', {})
    
    # 根据不同算法调整配置
    if algorithm == 'itransformer':
        # iTransformer的特定配置
        multi_rgan_config.update({
            'hidden_dim': config.get('hidden_dim', 128),
            'num_layers': config.get('num_layers', 3),
            'dropout': config.get('dropout', 0.1),
            'use_attention': True  # iTransformer特有
        })
    elif algorithm == 'timemixer':
        # TimeMixer的特定配置
        multi_rgan_config.update({
            'hidden_dim': config.get('hidden_dim', 256),
            'num_layers': config.get('num_layers', 4),
            'dropout': config.get('dropout', 0.2),
            'mixing_layers': True  # TimeMixer特有
        })
    elif algorithm == 'rgan':
        # 标准RGAN配置
        multi_rgan_config.update({
            'hidden_dim': config.get('hidden_dim', 128),
            'num_layers': config.get('num_layers', 2),
            'dropout': config.get('dropout', 0.3),
            'adversarial_training': True
        })
    elif algorithm == 'tsautoencoder':
        # 时间序列自编码器配置
        multi_rgan_config.update({
            'hidden_dim': config.get('hidden_dim', 64),
            'num_layers': config.get('num_layers', 2),
            'dropout': config.get('dropout', 0.1),
            'reconstruction_loss': True
        })
    
    # 设置标识符
    multi_rgan_config['algorithm_type'] = algorithm
    
    # 创建多通道模型
    model = create_multi_channel_rgan_model(multi_rgan_config)
    
    print(f"多通道 {algorithm.upper()} 模型创建完成")
    print(f"  - EEG通道数: {model.eeg_channels}")
    print(f"  - Eye通道数: {model.eye_channels}")
    print(f"  - 基础算法: {algorithm}")
    
    return model
