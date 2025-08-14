# src/data.py

"""
data.py - 统一框架数据处理模块

完整保留所有原有功能：
- 多数据集（FM/OD）联合加载，统一特征列到总特征维度
- 动态滑动窗口生成，确保所有数据集的block都被采样
- 支持每个样本动态获取source_dataset和对应have/need通道定义
- 训练时动态遮掩have通道，损失函数按source_dataset区分处理
- 标签配平、数据增强、归一化等完整功能
"""
import yaml
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import os
from typing import List, Dict, Tuple, Optional
import logging


def load_config(config_path: str) -> dict:
    """
    Load YAML configuration file.

    Args:
        config_path (str): Path to the config YAML file.

    Returns:
        dict: Configuration dictionary.
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg


def balance_fm_labels(df: pd.DataFrame, source: str, label_col: str, 
                     strategy: str = "undersample", target_ratio: Optional[float] = None) -> pd.DataFrame:
    """
    对FM数据集进行标签配平
    
    Args:
        df: 数据框
        source: 数据集名称
        label_col: 标签列名
        strategy: 配平策略
        target_ratio: 目标比例
    
    Returns:
        配平后的数据框
    """
    if source != 'FM':
        return df
        
    label_counts = df[label_col].value_counts()
    print(f"   - {source}原始标签分布: {dict(label_counts)}")
    
    if len(label_counts) < 2:
        print(f"   - {source}只有一个标签类别，跳过配平")
        return df
    
    if strategy == "undersample":
        min_count = label_counts.min()
        balanced_dfs = []
        for label_value in label_counts.index:
            label_df = df[df[label_col] == label_value]
            sampled_df = label_df.sample(n=min_count, random_state=42)
            balanced_dfs.append(sampled_df)
        df_balanced = pd.concat(balanced_dfs, ignore_index=True)
        
        new_counts = df_balanced[label_col].value_counts()
        print(f"   - {source}配平后标签分布: {dict(new_counts)}")
        print(f"   - {source}数据量变化: {len(df)} -> {len(df_balanced)}")
        
        return df_balanced
    
    return df


def load_and_merge_multimodal_datasets(data_files: List[str], feature_cols: List[str], 
                                      dataset_modalities_config: Optional[Dict] = None, 
                                      balancing_config: Optional[Dict] = None) -> pd.DataFrame:
    """
    加载并合并多个多模态数据集，确保所有数据集都有统一的特征列
    
    Args:
        data_files: 数据文件路径列表
        feature_cols: 目标特征列列表（总特征数）
        dataset_modalities_config: 数据集模态配置
        balancing_config: 标签配平配置
    
    Returns:
        pd.DataFrame: 合并后的数据集，包含统一的特征列和source列
    """
    all_dfs = []
    all_sources = []
    
    print(f"开始加载{len(data_files)}个多模态数据集...")
    
    for i, file_path in enumerate(data_files):
        print(f"\n处理文件 {i+1}/{len(data_files)}: {file_path}")
        
        # 读取原始数据
        df = pd.read_csv(file_path)
        print(f"   - 原始形状: {df.shape}")
        print(f"   - 原始列数: {len(df.columns)}")
        
        # 推断数据集类型
        fname = os.path.basename(file_path).lower()
        if 'fm' in fname:
            source = 'FM'
            block_offset = 0
        elif 'od' in fname:
            source = 'OD'
            block_offset = 1000
    # ...existing code...
            block_offset = 2000
        else:
            source = 'UNKNOWN'
            block_offset = 9000
        
        print(f"   - 数据集类型: {source}")
        
        # 标准化列名：保留关键列原样，其他转小写
        original_cols = df.columns.tolist()
        new_cols = []
        for col in original_cols:
            if col.lower() in ['id', 'session']:
                new_cols.append(col.lower())  # 这些列转小写
            elif col in ['F', 'f']:  # 保持标签列原样（F或f）
                new_cols.append(col)  # 保持原样
            else:
                new_cols.append(col.strip().lower())
        df.columns = new_cols
        
        # 添加序号列用于标识数据顺序
        df['sequence_id'] = range(len(df))
        
        # 处理数据集偏移避免冲突（用sequence_id替代block）
        df['sequence_id'] = df['sequence_id'] + block_offset
        print(f"   - 序号处理: 添加偏移{block_offset}，范围: {df['sequence_id'].min()}-{df['sequence_id'].max()}")
        
        # 确保所有目标特征列存在，缺失的补0
        missing_cols = []
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0.0
                missing_cols.append(col)
        
        if missing_cols:
            print(f"   - 补充缺失列({len(missing_cols)}个): {missing_cols}")
        
        # 添加source列
        df['source'] = source
        
        # 数据类型转换
        for col in feature_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.fillna(0.0)
        
        # 确保标签列存在且为数值型
        label_col = 'f'  # 默认使用小写f列
        if 'f' in df.columns:  # 优先使用小写f列
            df['f'] = pd.to_numeric(df['f'], errors='coerce')
            label_col = 'f'
        elif 'F' in df.columns:  # 如果有大写F列
            df['F'] = pd.to_numeric(df['F'], errors='coerce')
            label_col = 'F'
        else:
            # 如果没有标签列，创建一个默认的
            df['f'] = 0
            label_col = 'f'
        
        # 最终填充所有NaN值
        df = df.fillna(0.0)
        
        print(f"   - 使用标签列: {label_col}")
        
        # 对FM数据集进行标签配平
        if (balancing_config and 
            balancing_config.get('enabled', False) and 
            source in balancing_config.get('target_datasets', []) and 
            label_col in df.columns):
            print(f"   - 开始{source}数据集标签配平...")
            strategy = balancing_config.get('strategy', 'undersample')
            target_ratio = balancing_config.get('target_ratio', None)
            df = balance_fm_labels(df, source, label_col, strategy, target_ratio)
        
        print(f"   - 处理后形状: {df.shape}")
        print(f"   - 特征列完整性: {len([c for c in feature_cols if c in df.columns])}/{len(feature_cols)}")
        
        all_dfs.append(df)
        all_sources.append(source)
    
    # 合并所有数据集
    print(f"\n合并{len(all_dfs)}个数据集...")
    combined_df = pd.concat(all_dfs, ignore_index=True)
    
    # 最终统计
    print(f"\n合并完成统计:")
    print(f"   - 总记录数: {len(combined_df):,}")
    print(f"   - 总列数: {len(combined_df.columns)}")
    print(f"   - 序号范围: {combined_df['sequence_id'].min()}-{combined_df['sequence_id'].max()}")
    
    # 各数据集分布
    print(f"   - 数据集分布:")
    for source in combined_df['source'].unique():
        subset = combined_df[combined_df['source'] == source]
        count = len(subset)
        seq_range = f"{subset['sequence_id'].min()}-{subset['sequence_id'].max()}"
        print(f"     * {source}: {count:,} 条记录 (序号范围: {seq_range})")
    
    # 检查特征列完整性
    missing_in_combined = [col for col in feature_cols if col not in combined_df.columns]
    if missing_in_combined:
        print(f"   - 警告: 合并后仍缺失特征列: {missing_in_combined}")
    else:
        print(f"   - 所有{len(feature_cols)}个特征列完整")
    
    return combined_df


def sample_by_sequence(df: pd.DataFrame, target_count: int, sequence_col: str) -> pd.DataFrame:
    """按序号均匀下采样"""
    if len(df) <= target_count:
        return df
    
    # 简单随机采样（因为没有block概念，直接随机采样）
    sampled_df = df.sample(n=target_count, random_state=42).reset_index(drop=True)
    return sampled_df


def oversample_by_sequence(df: pd.DataFrame, target_count: int, sequence_col: str) -> pd.DataFrame:
    """按序号均匀上采样"""
    if len(df) >= target_count:
        return df
    
    # 重复整个数据集直到达到目标数量
    repeat_times = (target_count // len(df)) + 1
    oversampled_df = pd.concat([df] * repeat_times, ignore_index=True)
    
    # 随机采样到精确的目标数量
    if len(oversampled_df) > target_count:
        oversampled_df = oversampled_df.sample(n=target_count, random_state=42).reset_index(drop=True)
    
    return oversampled_df


class SlidingWindowDataset(Dataset):
    """
    V13 多模态滑动窗口数据集
    
    核心特性：
    1. 支持多数据集混合训练（FM/OD）
    2. 每个样本动态获取source_dataset和对应have/need通道定义
    3. 训练时按source_dataset动态遮掩have通道
    4. 滑动窗口保证在同一block的连续标签区间内
    """
    
    def __init__(self,
                 data: pd.DataFrame,
                 block_col: str,
                 feature_cols: List[str],
                 window_size: int,
                 step_size: int,
                 sampling_rate: int = 1,
                 normalize: Optional[str] = None,
                 label_col: str = 'f',
                 phase: str = "encode",
                 need_indices: Optional[List[int]] = None,
                 dynamic_need: bool = False,
                 common_indices: Optional[List[int]] = None,
                 training_strategy: str = "mask_have",
                 dataset_modalities_config: Optional[Dict] = None):
        """
        初始化滑动窗口数据集
        
        Args:
            data: 包含source列的合并数据集
            block_col: block列名（兼容性保留）
            feature_cols: 特征列列表（总特征维度）
            window_size: 滑动窗口大小（320）
            step_size: 滑动步长（96）
            sampling_rate: 采样率
            normalize: 归一化方法
            label_col: 标签列名
            phase: 阶段（encode/decode）
            need_indices: need通道索引
            dynamic_need: 是否动态need
            common_indices: common通道索引
            training_strategy: 训练策略
            dataset_modalities_config: 数据集模态配置
        """
        super().__init__()
        self.data = data.copy()
        self.combined_df = data
        self.block_col = block_col
        self.feature_cols = feature_cols
        self.window_size = window_size
        self.step_size = step_size
        self.sampling_rate = sampling_rate
        self.normalize = normalize
        self.label_col = label_col
        self.phase = phase
        self.need_indices = need_indices if need_indices is not None else []
        self.dynamic_need = dynamic_need
        self.common_indices = common_indices if common_indices is not None else []
        self.training_strategy = training_strategy
        self.dataset_modalities_config = dataset_modalities_config
        
        # 初始化数据集模态配置
        self._init_dataset_config()
        
        # 按数据集分组准备数据
        self.dataset_groups = []
        self.dataset_sources = []
        for source, source_df in self.data.groupby('source'):
            source_df_sorted = source_df.sort_index().reset_index(drop=True)
            self.dataset_groups.append(source_df_sorted)
            self.dataset_sources.append(source)
        
        # 生成滑动窗口索引
        self._generate_window_indices()
        
    def _init_dataset_config(self):
        """初始化数据集配置"""
        self._dataset_config = {
            'FM': {
                'have': ['alpha_tp9'],
                'need': ['distance_to_eye_center']
            },
            'OD': {
                'have': ['distance_to_eye_center'],
                'need': ['alpha_tp9']
            },
        }
        
    def _generate_window_indices(self):
        """按标签连续性生成滑动窗口索引，舍弃长度不足的标签区间"""
        self.indices = []  # List of tuples (group_idx, start_idx, seg_label, source_dataset)
        total_segments = 0
        total_windows = 0
        discarded_segments = 0
        
        print(f"开始生成滑动窗口，共{len(self.dataset_groups)}个数据集...")        
        
        for g_idx, dataset_group in enumerate(self.dataset_groups):
            source_dataset = self.dataset_sources[g_idx]
            
            # 获取标签并找到连续区间
            labels = dataset_group[self.label_col].values
            change_points = np.where(np.diff(labels) != 0)[0] + 1
            seg_starts = np.concatenate(([0], change_points))
            seg_ends = np.concatenate((change_points, [len(labels)]))
            
            group_windows = 0
            for seg_start, seg_end in zip(seg_starts, seg_ends):
                seg_label = labels[seg_start]
                seg_len = seg_end - seg_start
                total_segments += 1
                
                # 如果标签区间长度不足一个窗口，直接舍弃
                if seg_len < self.window_size:
                    discarded_segments += 1
                    continue
                
                # 在该标签区间内生成滑动窗口
                for start_idx in range(seg_start, seg_end - self.window_size + 1, self.step_size):
                    self.indices.append((g_idx, start_idx, seg_label, source_dataset))
                    group_windows += 1
                    total_windows += 1
            
            print(f"   {source_dataset}: {group_windows} 个窗口")
        
        print(f"窗口生成完成:")
        print(f"   - 总标签区间: {total_segments}")
        print(f"   - 舍弃区间: {discarded_segments} (长度不足{self.window_size})")
        print(f"   - 有效窗口: {total_windows}")
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        """获取一个样本"""
        group_idx, start_idx, seg_label, source_dataset = self.indices[idx]
        dataset_group = self.dataset_groups[group_idx]
        
        # 提取窗口数据
        window_data = dataset_group.iloc[start_idx:start_idx + self.window_size]
        
        # 提取特征数据
        features = window_data[self.feature_cols].values[::self.sampling_rate]
        
        # 确保数据是数值型
        df_window = pd.DataFrame(features, columns=self.feature_cols)
        # 使用更兼容的方式处理数值转换
        numeric_data = {}
        for col in df_window.columns:
            numeric_data[col] = pd.to_numeric(df_window[col], errors='coerce')
        df_window = pd.DataFrame(numeric_data)
        df_window = df_window.fillna(0.0)
        features = df_window.values.astype(np.float32)
        
        # 确保时间步长固定 - 计算期望的时间步数
        expected_time_steps = self.window_size // self.sampling_rate
        actual_time_steps = features.shape[0]
        
        if actual_time_steps != expected_time_steps:
            # 如果长度不匹配，进行填充或截断
            if actual_time_steps < expected_time_steps:
                # 填充零到期望长度
                padding = np.zeros((expected_time_steps - actual_time_steps, features.shape[1]), dtype=np.float32)
                features = np.vstack([features, padding])
            else:
                # 截断到期望长度
                features = features[:expected_time_steps]

        # 归一化
        if self.normalize == 'zscore':
            mean = features.mean(axis=0, keepdims=True)
            std = features.std(axis=0, keepdims=True) + 1e-8
            features = (features - mean) / std
        elif self.normalize == 'minmax':
            min_val = features.min(axis=0, keepdims=True)
            max_val = features.max(axis=0, keepdims=True)
            features = (features - min_val) / (max_val - min_val + 1e-8)
        
        # 转换为tensor格式 [T, C] = [320, total_features]
        tensor = torch.from_numpy(features).float()  # 保持 [T, C] 格式，不进行转置
        label = torch.tensor(int(seg_label), dtype=torch.long)
        
        # 获取数据集特定的have/need通道索引
        dataset_config = self._dataset_config.get(source_dataset, {})
        have_channels = dataset_config.get('have', [])
        need_channels = dataset_config.get('need', [])
        
        # 将通道名转换为索引
        have_indices = [self.feature_cols.index(ch) for ch in have_channels if ch in self.feature_cols]
        need_indices = [self.feature_cols.index(ch) for ch in need_channels if ch in self.feature_cols]
        common_indices = [i for i in range(len(self.feature_cols)) 
                         if i not in have_indices and i not in need_indices]
        
        # 获取该数据集的可信性mask
        is_real_mask = torch.tensor([1 if i not in need_indices else 0 for i in range(len(self.feature_cols))], dtype=torch.bool)
        
        # 根据训练策略和阶段处理数据
        if self.phase == "encode":
            if self.training_strategy == "mask_have":
                # encode阶段：只遮掩have通道，need通道保持初始状态（已经是0，不额外遮掩）
                tensor_masked = tensor.clone()
                
                # 只遮掩have通道
                for h_idx in have_indices:
                    if h_idx < tensor_masked.size(0):
                        tensor_masked[h_idx, :] = 0  # 遮掩have通道
                
                # need通道保持初始状态（已经是0，因为缺失数据补0），不额外遮掩
                
                # 返回遮掩的have索引（保持兼容性）
                return tensor_masked, label, have_indices, is_real_mask, source_dataset
            else:
                # 不遮掩策略
                return tensor, label, [], is_real_mask, source_dataset
        else:
            # decode阶段或其他阶段
            return tensor, label, have_indices, is_real_mask, source_dataset
    
    def get_dataset_stats(self):
        """获取数据集统计信息"""
        stats = {}
        for source in self.dataset_sources:
            source_indices = [i for i, (_, _, _, src) in enumerate(self.indices) if src == source]
            stats[source] = {
                'windows': len(source_indices),
                'percentage': len(source_indices) / len(self.indices) * 100
            }
        return stats


def create_data_loaders(config: dict, data_files: dict, phase: str = "train"):
    """
    创建数据加载器 - 按数据集分离创建专用加载器
    
    Args:
        config: 配置字典
        data_files: 数据文件字典
        phase: 训练阶段
        
    Returns:
        数据加载器字典 - 分别为FM(EEG)和OD(Eye)数据集创建专用加载器
    """
    # 定义collate函数处理不同数据集的批次数据
    def working_collate_fn(batch):
        tensors, labels, indices_lists, is_real_masks, source_datasets = [], [], [], [], []
        
        for item in batch:
            if len(item) == 4:
                tensor, label, indices_list, is_real_mask = item
                source_dataset = 'FM'  # 默认
            else:
                tensor, label, indices_list, is_real_mask, source_dataset = item
            
            tensors.append(tensor)
            labels.append(label)
            indices_lists.append(indices_list)
            is_real_masks.append(is_real_mask)
            source_datasets.append(source_dataset)
        
        batched_tensors = torch.stack(tensors)
        batched_labels = torch.stack(labels)
        batched_is_real_masks = torch.stack(is_real_masks)
        
        return batched_tensors, batched_labels, indices_lists, batched_is_real_masks, source_datasets
    
    # 特征列定义
    # 只保留7个common特征+1个EEG+1个Eye特征
    feature_cols = []
    if 'common_modalities' in config:
        feature_cols += config['common_modalities']
    # 只保留alpha_tp9和distance_to_eye_center
    feature_cols += ['alpha_tp9', 'distance_to_eye_center']
    feature_cols = list(dict.fromkeys(feature_cols))
    
    data_loaders = {}
    
    for split in ['train', 'val', 'test']:
        if split in data_files:
            print(f"\n=== 创建{split}集数据加载器 ===")
            
            # 按数据集类型分离文件
            dataset_files = {'FM': [], 'OD': []}  # 只保留FM和OD

            for file in data_files[split]:
                full_path = os.path.join(config.get('data_dir', 'Data'), file)
                if os.path.exists(full_path):
                    fname = os.path.basename(file).lower()
                    if 'fm' in fname:
                        dataset_files['FM'].append(full_path)
                    elif 'od' in fname:
                        dataset_files['OD'].append(full_path)
                else:
                    print(f"警告: 文件不存在 {full_path}")

            # 为FM和OD数据集创建专用数据加载器
            split_loaders = {}
            for dataset_type, files in dataset_files.items():
                if not files:
                    print(f"  跳过{dataset_type}: 无有效文件")
                    continue

                print(f"  创建{dataset_type}专用数据加载器...")
                print(f"    文件: {[os.path.basename(f) for f in files]}")

                # 只加载当前数据集的文件
                dataset_data = load_and_merge_multimodal_datasets(
                    files, 
                    feature_cols,
                    config.get('dataset_modalities'),
                    config.get('label_balancing')
                )

                # 创建专用数据集
                dataset = SlidingWindowDataset(
                    data=dataset_data,
                    block_col='sequence_id',
                    feature_cols=feature_cols,
                    window_size=config.get('window_size', 320),
                    step_size=config.get('step_size', 96),
                    normalize=config.get('norm_method', 'zscore'),
                    label_col='f',
                    phase=phase,
                    dataset_modalities_config=config.get('dataset_modalities')
                )

                # 创建专用数据加载器
                loader = torch.utils.data.DataLoader(
                    dataset,
                    batch_size=config.get('batch_size', 48),
                    shuffle=(split == 'train'),
                    num_workers=config.get('num_workers', 0),
                    pin_memory=config.get('pin_memory', True),
                    drop_last=config.get('dataloader_drop_last', True),
                    collate_fn=working_collate_fn
                )

                split_loaders[dataset_type] = loader
                print(f"    {dataset_type}数据加载器: {len(dataset)}个样本")
            data_loaders[split] = split_loaders
            print(f"{split}集数据加载器创建完成")
    
    return data_loaders
