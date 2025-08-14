"""
多通道iTransformer实现
为每个EEG和Eye通道训练独立的iTransformer模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class MultiChannelITransformerModel(nn.Module):
    """多通道iTransformer模型，为每个通道训练独立的Transformer"""
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.channels = self._get_channels_config()
        
        # 为每个通道创建独立的iTransformer
        self.channel_models = nn.ModuleDict()
        
        for channel_name in self.channels.keys():
            self.channel_models[channel_name] = ITransformerBlock(
                enc_in=config.get('enc_in', 7),  # 输入特征数
                c_out=1,  # 每个通道输出1个特征
                seq_len=config.get('seq_len', 320),
                pred_len=config.get('pred_len', 320),
                d_model=config.get('d_model', 128),
                n_heads=config.get('n_heads', 8),
                e_layers=config.get('e_layers', 2),
                d_layers=config.get('d_layers', 1),
                d_ff=config.get('d_ff', 256),
                dropout=config.get('dropout', 0.1)
            )
        
        logger.info(f"创建了{len(self.channel_models)}个独立的iTransformer通道模型")
    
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
            
        logger.debug(f"任务 {task_name} 映射到通道 {channel_name}")
        return self.forward(x, channel_name)


class ITransformerBlock(nn.Module):
    """单个iTransformer块实现"""
    
    def __init__(self, enc_in: int, c_out: int, seq_len: int, pred_len: int,
                 d_model: int = 128, n_heads: int = 8, e_layers: int = 2,
                 d_layers: int = 1, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.c_out = c_out
        self.d_model = d_model
        
        # 输入投影
        self.enc_embedding = DataEmbedding(enc_in, d_model, dropout)
        
        # Encoder层
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, attention_dropout=dropout),
                        d_model, n_heads
                    ),
                    d_model,
                    d_ff,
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
        
        # Encoder
        enc_out, _ = self.encoder(enc_out)  # [batch_size, seq_len, d_model]
        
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
        pe.require_grad = False
        
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(np.log(10000.0) / d_model)).exp()
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, :x.size(1)]


class Encoder(nn.Module):
    """Encoder"""
    
    def __init__(self, attn_layers: List[nn.Module]):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask)
            attns.append(attn)
        return x, attns


class EncoderLayer(nn.Module):
    """Encoder层"""
    
    def __init__(self, attention: nn.Module, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)
        x = self.norm1(x)
        
        y = x
        y = self.dropout(F.relu(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        
        return self.norm2(x + y), attn


class AttentionLayer(nn.Module):
    """注意力层"""
    
    def __init__(self, attention: nn.Module, d_model: int, n_heads: int):
        super().__init__()
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.out_projection = nn.Linear(d_model, d_model)
        self.n_heads = n_heads
        
    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        
        out, attn = self.inner_attention(queries, keys, values, attn_mask)
        out = out.view(B, L, -1)
        
        return self.out_projection(out), attn


class FullAttention(nn.Module):
    """全注意力机制"""
    
    def __init__(self, mask_flag: bool = True, scale: Optional[float] = None, attention_dropout: float = 0.1):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.dropout = nn.Dropout(attention_dropout)
        
    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / np.sqrt(E)
        
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        
        if self.mask_flag and attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores.masked_fill_(attn_mask, -np.inf)
            else:
                scores = scores + attn_mask
        
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)
        
        return V.contiguous(), A


def create_multi_channel_itransformer_model(config: Dict) -> MultiChannelITransformerModel:
    """创建多通道iTransformer模型的工厂函数"""
    
    # 合并多通道配置
    model_config = config.copy()
    if 'multi_channel_config' in config:
        model_config.update(config['multi_channel_config'])
    
    # 添加算法特定配置
    if 'multi_itransformer' in config:
        model_config.update(config['multi_itransformer'])
    
    logger.info("创建多通道iTransformer模型")
    return MultiChannelITransformerModel(model_config)


if __name__ == "__main__":
    # 测试代码
    config = {
        'enc_in': 7,
        'seq_len': 320,
        'pred_len': 320,
        'd_model': 128,
        'n_heads': 8,
        'e_layers': 2,
        'd_layers': 1,
        'd_ff': 256,
        'dropout': 0.1,
        'eeg_channels': {
            'alpha_tp9': {'target_feature': 'alpha_tp9'},
        },
        'eye_channels': {
            'distance_to_eye_center': {'target_feature': 'distance_to_eye_center'},
        }
    }
    
    model = create_multi_channel_itransformer_model(config)
    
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
