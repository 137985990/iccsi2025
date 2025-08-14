"""
多通道TimeMixer实现
为每个EEG和Eye通道训练独立的TimeMixer模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class MultiChannelTimeMixerModel(nn.Module):
    """多通道TimeMixer模型，为每个通道训练独立的TimeMixer"""
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.mode = 'generation'  # 默认模式为生成
        self.channels = self._get_channels_config()
        
        logger.info(f"TimeMixer 配置的通道: {list(self.channels.keys())}")
        
        # 为每个通道创建独立的TimeMixer
        self.channel_models = nn.ModuleDict()
        
        for channel_name in self.channels.keys():
            self.channel_models[channel_name] = TimeMixerBlock(
                enc_in=config.get('enc_in', 7),  # 输入特征数
                c_out=1,  # 每个通道输出1个特征
                seq_len=config.get('seq_len', 320),
                pred_len=config.get('pred_len', 320),
                d_model=config.get('d_model', 128),
                d_ff=config.get('d_ff', 256),
                n_heads=config.get('n_heads', 8),
                e_layers=config.get('e_layers', 2),
                dropout=config.get('dropout', 0.1)
            )
        
        logger.info(f"创建了{len(self.channel_models)}个独立的TimeMixer通道模型: {list(self.channel_models.keys())}")
    
    def _get_channels_config(self) -> Dict:
        """获取通道配置"""
        channels = {}
        
        # EEG通道
        if 'eeg_channels' in self.config:
            channels.update(self.config['eeg_channels'])
        
        # Eye通道  
        if 'eye_channels' in self.config:
            channels.update(self.config['eye_channels'])
            
        return channels
    
    def forward(self, x: torch.Tensor, channel_name: str) -> torch.Tensor:
        """
        前向传播 - 单通道
        Args:
            x: 输入张量 [batch_size, seq_len, enc_in]
            channel_name: 通道名称
        Returns:
            生成的特征 [batch_size, pred_len, 1]
        """
        if channel_name not in self.channel_models:
            raise ValueError(f"未知通道: {channel_name}")
        
        return self.channel_models[channel_name](x)
    
    def forward_all_channels(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播 - 所有通道
        Args:
            x: 输入张量 [batch_size, seq_len, enc_in]
        Returns:
            各通道生成的特征字典
        """
        outputs = {}
        for channel_name in self.channel_models.keys():
            outputs[channel_name] = self.channel_models[channel_name](x)
        return outputs
    
    def get_channel_model(self, channel_name: str) -> nn.Module:
        """获取指定通道的模型"""
        return self.channel_models.get(channel_name)
    
    def get_channel_names(self) -> List[str]:
        """获取所有通道名称"""
        return list(self.channel_models.keys())
    
    def set_mode(self, mode: str):
        """设置模型模式"""
        self.mode = mode
    
    def get_generation_output(self, x: torch.Tensor, task_name: str) -> torch.Tensor:
        """获取生成任务的输出"""
        # 解析任务名获取通道名 - 支持新格式和旧格式
        if task_name.startswith('C_to_'):
            feature_name = task_name.replace('C_to_', '')
            
            # 真实特征名到通道名的映射
            eeg_features = ['alpha_tp9']
            eye_features = ['distance_to_eye_center']
            
            if feature_name in eeg_features:
                # EEG特征映射到EEG_1, EEG_2等
                channel_idx = eeg_features.index(feature_name) + 1
                channel_name = f'EEG_{channel_idx}'
            elif feature_name in eye_features:
                # Eye特征映射到Eye_1, Eye_2等
                channel_idx = eye_features.index(feature_name) + 1
                channel_name = f'Eye_{channel_idx}'
            elif task_name.startswith('C_to_EEG_'):
                # 兼容旧格式
                channel_idx = int(task_name.split('_')[-1])
                channel_name = f'EEG_{channel_idx}'
            elif task_name.startswith('C_to_Eye_'):
                # 兼容旧格式
                channel_idx = int(task_name.split('_')[-1])
                channel_name = f'Eye_{channel_idx}'
            else:
                raise ValueError(f"未知任务: {task_name}")
        else:
            raise ValueError(f"未知任务: {task_name}")
        
        logger.debug(f"任务 {task_name} -> 通道 {channel_name}")
        logger.debug(f"可用通道: {list(self.channel_models.keys())}")
        
        if channel_name not in self.channel_models:
            raise ValueError(f"未知通道: {channel_name}，可用通道: {list(self.channel_models.keys())}")
        
        # 生成单通道数据
        generated = self.channel_models[channel_name](x)  # [B, T, 1]
        return generated
    
    def get_classification_features(self, x: torch.Tensor) -> torch.Tensor:
        """获取分类任务的特征（TimeMixer主要用于生成，分类功能简化实现）"""
        # 对于TimeMixer，我们简单地返回输入特征的平均池化
        return torch.mean(x, dim=1)  # [B, enc_in]


class TimeMixerBlock(nn.Module):
    """单个TimeMixer块实现"""
    
    def __init__(self, enc_in: int, c_out: int, seq_len: int, pred_len: int,
                 d_model: int = 128, d_ff: int = 256, n_heads: int = 8,
                 e_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.c_out = c_out
        self.d_model = d_model
        
        # 输入投影
        self.enc_embedding = DataEmbedding(enc_in, d_model, dropout)
        
        # TimeMixer层
        self.encoder = TimeMixerEncoder(
            [
                TimeMixerLayer(
                    d_model=d_model,
                    d_ff=d_ff,
                    n_heads=n_heads,
                    seq_len=seq_len,
                    dropout=dropout
                ) for _ in range(e_layers)
            ]
        )
        
        # 输出投影
        self.projection = nn.Linear(d_model, c_out, bias=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, enc_in]
        Returns:
            [batch_size, pred_len, c_out]
        """
        # 输入嵌入
        enc_out = self.enc_embedding(x)  # [batch_size, seq_len, d_model]
        
        # TimeMixer编码
        enc_out = self.encoder(enc_out)  # [batch_size, seq_len, d_model]
        
        # 投影到输出维度
        out = self.projection(enc_out)  # [batch_size, seq_len, c_out]
        
        # 如果pred_len与seq_len不同，进行调整
        if self.pred_len != self.seq_len:
            if self.pred_len < self.seq_len:
                out = out[:, :self.pred_len, :]
            else:
                # 简单重复最后的时间步
                last_step = out[:, -1:, :].repeat(1, self.pred_len - self.seq_len, 1)
                out = torch.cat([out, last_step], dim=1)
        
        return out


class DataEmbedding(nn.Module):
    """数据嵌入层"""
    
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


class TokenEmbedding(nn.Module):
    """Token嵌入"""
    
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=1, padding_mode='circular', bias=False)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class PositionalEmbedding(nn.Module):
    """位置嵌入"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.requires_grad = False
        
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(np.log(10000.0) / d_model)).exp()
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, :x.size(1)]


class TimeMixerEncoder(nn.Module):
    """TimeMixer编码器"""
    
    def __init__(self, layers: List[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class TimeMixerLayer(nn.Module):
    """TimeMixer层实现"""
    
    def __init__(self, d_model: int, d_ff: int, n_heads: int, seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.seq_len = seq_len
        
        # 时间混合
        self.time_mixer = TimeMixer(d_model, seq_len, dropout)
        
        # 特征混合
        self.feature_mixer = FeatureMixer(d_model, d_ff, dropout)
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 时间混合
        x = x + self.dropout(self.time_mixer(self.norm1(x)))
        
        # 特征混合
        x = x + self.dropout(self.feature_mixer(self.norm2(x)))
        
        return x


class TimeMixer(nn.Module):
    """时间维度混合器"""
    
    def __init__(self, d_model: int, seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        
        # 时间卷积
        self.temporal_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        
        # 时间门控
        self.gate = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 时间注意力
        self.time_attention = nn.MultiheadAttention(d_model, num_heads=8, dropout=dropout, batch_first=True)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model]
        Returns:
            [batch_size, seq_len, d_model]
        """
        residual = x
        
        # 时间卷积 [batch_size, seq_len, d_model] -> [batch_size, d_model, seq_len] -> [batch_size, seq_len, d_model]
        conv_out = self.temporal_conv(x.transpose(1, 2)).transpose(1, 2)
        
        # 门控机制
        gate_out = self.gate(x.transpose(1, 2)).transpose(1, 2)
        conv_out = conv_out * gate_out
        
        # 时间注意力
        attn_out, _ = self.time_attention(x, x, x)
        
        # 组合输出
        out = conv_out + attn_out
        return self.dropout(out)


class FeatureMixer(nn.Module):
    """特征维度混合器"""
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model]
        Returns:
            [batch_size, seq_len, d_model]
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return self.dropout(x)


def create_multi_channel_timemixer_model(config: Dict) -> MultiChannelTimeMixerModel:
    """创建多通道TimeMixer模型的工厂函数"""
    
    # 直接使用传入的配置（已经是multi_timemixer的配置）
    model_config = config.copy()
    
    # 如果还有嵌套的multi_channel_config，合并它
    if 'multi_channel_config' in config:
        model_config.update(config['multi_channel_config'])
    
    # 如果有timemixer配置也合并
    if 'timemixer' in config:
        model_config.update(config['timemixer'])
    
    logger.info("创建多通道TimeMixer模型")
    return MultiChannelTimeMixerModel(model_config)


if __name__ == "__main__":
    # 测试代码
    config = {
        'enc_in': 7,
        'seq_len': 320,
        'pred_len': 320,
        'd_model': 128,
        'd_ff': 256,
        'n_heads': 8,
        'e_layers': 2,
        'dropout': 0.1,
        'eeg_channels': {
            'alpha_tp9': {'target_feature': 'alpha_tp9'}
        },
        'eye_channels': {
            'distance_to_eye_center': {'target_feature': 'distance_to_eye_center'},
        }
    }
    
    model = create_multi_channel_timemixer_model(config)
    
    # 测试前向传播
    batch_size = 4
    x = torch.randn(batch_size, 320, 7)
    
    # 测试单通道
    output = model(x, 'alpha_tp9')
    print(f"单通道输出形状: {output.shape}")
    
    # 测试所有通道
    outputs = model.forward_all_channels(x)
    print(f"所有通道输出: {list(outputs.keys())}")
    for name, out in outputs.items():
        print(f"  {name}: {out.shape}")
