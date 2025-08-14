"""
多通道TSAutoEncoder实现
为每个EEG和Eye通道训练独立的时序自编码器模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class MultiChannelTSAutoEncoderModel(nn.Module):
    """多通道TSAutoEncoder模型，为每个通道训练独立的时序自编码器"""
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.channels = self._get_channels_config()
        
        # 为每个通道创建独立的TSAutoEncoder
        self.channel_models = nn.ModuleDict()
        
        for channel_name in self.channels.keys():
            self.channel_models[channel_name] = TSAutoEncoderBlock(
                enc_in=config.get('enc_in', 7),  # 输入特征数
                c_out=1,  # 每个通道输出1个特征
                seq_len=config.get('seq_len', 320),
                pred_len=config.get('pred_len', 320),
                d_model=config.get('d_model', 128),
                n_layers=config.get('n_layers', 3),
                dropout=config.get('dropout', 0.1)
            )
        
        logger.info(f"创建了{len(self.channel_models)}个独立的TSAutoEncoder通道模型")
    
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
    
    def get_generation_output(self, x: torch.Tensor, task_name: str) -> torch.Tensor:
        """
        生成输出的统一接口
        Args:
            x: 输入张量 [batch_size, seq_len, enc_in]
            task_name: 任务名称 (如 'C_to_alpha_tp9')
        Returns:
            生成的特征 [batch_size, pred_len, 1]
        """
        # 从task_name映射到配置文件中的通道名
        if task_name.startswith('C_to_'):
            feature_name = task_name.replace('C_to_', '')
            
            # 真实特征名到通道名的映射 - 与配置文件保持一致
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
            else:
                # 兼容旧格式，直接使用特征名
                channel_name = feature_name
        else:
            channel_name = task_name
            
        logger.debug(f"任务 {task_name} 映射到通道 {channel_name}")
        return self.forward(x, channel_name)
    
    def get_channel_model(self, channel_name: str) -> nn.Module:
        """获取指定通道的模型"""
        return self.channel_models.get(channel_name)
    
    def get_channel_names(self) -> List[str]:
        """获取所有通道名称"""
        return list(self.channel_models.keys())


class TSAutoEncoderBlock(nn.Module):
    """单个时序自编码器块实现"""
    
    def __init__(self, enc_in: int, c_out: int, seq_len: int, pred_len: int,
                 d_model: int = 128, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.c_out = c_out
        self.d_model = d_model
        self.n_layers = n_layers
        
        # 编码器
        self.encoder = TSEncoder(
            enc_in=enc_in,
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout
        )
        
        # 解码器
        self.decoder = TSDecoder(
            d_model=d_model,
            c_out=c_out,
            pred_len=pred_len,
            n_layers=n_layers,
            dropout=dropout
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, enc_in]
        Returns:
            [batch_size, pred_len, c_out]
        """
        # 编码
        encoded, hidden_states = self.encoder(x)  # [batch_size, seq_len, d_model]
        
        # 解码
        decoded = self.decoder(encoded, hidden_states)  # [batch_size, pred_len, c_out]
        
        return decoded


class TSEncoder(nn.Module):
    """时序编码器"""
    
    def __init__(self, enc_in: int, d_model: int, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        
        self.enc_in = enc_in
        self.d_model = d_model
        self.n_layers = n_layers
        
        # 输入投影
        self.input_projection = nn.Linear(enc_in, d_model)
        
        # 编码层
        self.encoder_layers = nn.ModuleList([
            TSEncoderLayer(d_model, dropout) for _ in range(n_layers)
        ])
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        
        # 层归一化
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: [batch_size, seq_len, enc_in]
        Returns:
            encoded: [batch_size, seq_len, d_model]
            hidden_states: List of hidden states from each layer
        """
        # 输入投影
        x = self.input_projection(x)  # [batch_size, seq_len, d_model]
        
        # 位置编码
        x = self.pos_encoding(x)
        
        # 编码层
        hidden_states = []
        for layer in self.encoder_layers:
            x = layer(x)
            hidden_states.append(x)
        
        # 最终归一化
        x = self.norm(x)
        
        return x, hidden_states


class TSEncoderLayer(nn.Module):
    """时序编码器层"""
    
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        
        # 时间卷积
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        )
        
        # 自注意力
        self.self_attention = nn.MultiheadAttention(d_model, num_heads=8, dropout=dropout, batch_first=True)
        
        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model]
        Returns:
            [batch_size, seq_len, d_model]
        """
        # 时间卷积
        residual = x
        conv_out = self.temporal_conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm1(residual + self.dropout(conv_out))
        
        # 自注意力
        residual = x
        attn_out, _ = self.self_attention(x, x, x)
        x = self.norm2(residual + self.dropout(attn_out))
        
        # 前馈网络
        residual = x
        ff_out = self.feed_forward(x)
        x = self.norm3(residual + self.dropout(ff_out))
        
        return x


class TSDecoder(nn.Module):
    """时序解码器"""
    
    def __init__(self, d_model: int, c_out: int, pred_len: int, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        
        self.d_model = d_model
        self.c_out = c_out
        self.pred_len = pred_len
        self.n_layers = n_layers
        
        # 解码层
        self.decoder_layers = nn.ModuleList([
            TSDecoderLayer(d_model, dropout) for _ in range(n_layers)
        ])
        
        # 时间投影层 - 调整序列长度
        self.temporal_projection = nn.Linear(d_model, d_model)
        
        # 输出投影
        self.output_projection = nn.Linear(d_model, c_out)
        
        # 层归一化
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, encoded: torch.Tensor, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            encoded: [batch_size, seq_len, d_model]
            hidden_states: List of hidden states from encoder
        Returns:
            [batch_size, pred_len, c_out]
        """
        x = encoded
        
        # 解码层（可以使用编码器的隐藏状态进行跳跃连接）
        for i, layer in enumerate(self.decoder_layers):
            # 跳跃连接
            if i < len(hidden_states):
                x = x + hidden_states[-(i+1)]  # 反向使用隐藏状态
            x = layer(x)
        
        # 归一化
        x = self.norm(x)
        
        # 序列长度调整
        if x.size(1) != self.pred_len:
            if self.pred_len < x.size(1):
                x = x[:, :self.pred_len, :]
            else:
                # 插值调整序列长度
                x = F.interpolate(
                    x.transpose(1, 2), 
                    size=self.pred_len, 
                    mode='linear', 
                    align_corners=False
                ).transpose(1, 2)
        
        # 输出投影
        output = self.output_projection(x)  # [batch_size, pred_len, c_out]
        
        return output


class TSDecoderLayer(nn.Module):
    """时序解码器层"""
    
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        
        # 时间反卷积
        self.temporal_deconv = nn.Sequential(
            nn.ConvTranspose1d(d_model, d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.ConvTranspose1d(d_model, d_model, kernel_size=3, padding=1)
        )
        
        # 自注意力
        self.self_attention = nn.MultiheadAttention(d_model, num_heads=8, dropout=dropout, batch_first=True)
        
        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model]
        Returns:
            [batch_size, seq_len, d_model]
        """
        # 时间反卷积
        residual = x
        deconv_out = self.temporal_deconv(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm1(residual + self.dropout(deconv_out))
        
        # 自注意力
        residual = x
        attn_out, _ = self.self_attention(x, x, x)
        x = self.norm2(residual + self.dropout(attn_out))
        
        # 前馈网络
        residual = x
        ff_out = self.feed_forward(x)
        x = self.norm3(residual + self.dropout(ff_out))
        
        return x


class PositionalEncoding(nn.Module):
    """位置编码"""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0), :].transpose(0, 1)
        return self.dropout(x)


def create_multi_channel_tsautoencoder_model(config: Dict) -> MultiChannelTSAutoEncoderModel:
    """创建多通道TSAutoEncoder模型的工厂函数"""
    
    # 合并多通道配置
    model_config = config.copy()
    if 'multi_channel_config' in config:
        model_config.update(config['multi_channel_config'])
    
    # 添加算法特定配置
    if 'tsautoencoder' in config:
        model_config.update(config['tsautoencoder'])
    
    logger.info("创建多通道TSAutoEncoder模型")
    return MultiChannelTSAutoEncoderModel(model_config)


if __name__ == "__main__":
    # 测试代码
    config = {
        'enc_in': 7,
        'seq_len': 320,
        'pred_len': 320,
        'd_model': 128,
        'n_layers': 3,
        'dropout': 0.1,
        'eeg_channels': {
            'alpha_tp9': {'target_feature': 'alpha_tp9'},
        },
        'eye_channels': {
            'distance_to_eye_center': {'target_feature': 'distance_to_eye_center'},
        }
    }
    
    model = create_multi_channel_tsautoencoder_model(config)
    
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
