"""
PyTorch DataLoader 采样器。

包含:
  - ProgressivelyBalancedSampler:  渐进式难样本采样（实例平衡 → 复杂度加权）
"""

import numpy as np
import torch
from torch.utils.data import Sampler

from .polygon_utils import rings_to_lines


class ProgressivelyBalancedSampler(Sampler):
    """
    渐进式难样本采样策略：
      阶段1 (epoch 0 ~ warmup_epochs): 从实例平衡 直接过渡到 复杂度加权采样
      阶段2 (warmup_epochs ~ end):     保持复杂度加权不变
    weight_mode:
      "power" — bin 权重 ∝ (label+1)^gamma  (幂函数)
      "exp"   — bin 权重 ∝ exp(gamma * label) (指数函数，更激进)
    """
    def __init__(self, dataset, line_delta=10, epochs=100, warmup_epochs=150, gamma=1.0, weight_mode="exp"):
        self.dataset = dataset
        self.line_delta = line_delta
        self.epochs = epochs
        self.warmup_epochs = warmup_epochs
        self.gamma = gamma
        self.weight_mode = weight_mode
        self.current_epoch = 0

        # 按去重线段数量分箱
        line_nums = []
        for item in dataset.data:
            if 'l_num' in item:
                line_nums.append(int(item['l_num']))
            else:
                lines = rings_to_lines(item['order'])
                line_nums.append(len(lines))
        self.labels = [int(n // line_delta) for n in line_nums]

        unique_labels, label_counts = np.unique(self.labels, return_counts=True)
        self.num_samples = len(dataset.data)

        self.unique_labels = unique_labels
        self.label_counts = label_counts
        self.instance_probs = label_counts / self.num_samples  # 实例平衡概率

        # 复杂度加权概率: bin_index 越大(线段越多)权重越高
        if weight_mode == "exp":
            complexity_weights = np.array([np.exp(gamma * label) for label in unique_labels], dtype=np.float64)
        else:
            complexity_weights = np.array([(label + 1) ** gamma for label in unique_labels], dtype=np.float64)
        self.complexity_probs = complexity_weights / complexity_weights.sum()

        self.label_to_indices = {label: [] for label in unique_labels}
        for idx, label in enumerate(self.labels):
            self.label_to_indices[label].append(idx)

        self.update_weights()

    def update_epoch(self, epoch):
        self.current_epoch = epoch
        self.update_weights()

    def update_weights(self):
        if self.current_epoch < self.warmup_epochs:
            # 阶段1: 实例平衡 -> 复杂度加权
            t = min(self.current_epoch / max(self.warmup_epochs - 1, 1), 1.0)
            bin_probs = (1 - t) * self.instance_probs + t * self.complexity_probs
        else:
            # 阶段2: 保持复杂度加权
            bin_probs = self.complexity_probs

        self.weights = torch.zeros(self.num_samples, dtype=torch.float64)
        for label, prob in zip(self.unique_labels, bin_probs):
            indices = self.label_to_indices[label]
            self.weights[indices] = prob / len(indices)

        self.weights = self.weights / self.weights.sum()

    def __iter__(self):
        indices = np.random.choice(
            len(self.labels),
            size=self.num_samples,
            replace=True,
            p=self.weights.numpy()
        )
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def get_distribution_info(self):
        in_warmup = self.current_epoch < self.warmup_epochs
        t = min(self.current_epoch / max(self.warmup_epochs - 1, 1), 1.0) if in_warmup else 1.0
        return {
            'epoch': self.current_epoch,
            'phase': 'warmup' if in_warmup else 'hard',
            'progress': round(t, 4),
            'label_distribution': {
                f"lines_{label*self.line_delta}-{(label+1)*self.line_delta-1}": int(count)
                for label, count in zip(self.unique_labels, self.label_counts)
            },
            'current_bin_probs': {
                f"bin_{label}": round(float(self.weights[self.label_to_indices[label][0]] * len(self.label_to_indices[label])), 4)
                for label in self.unique_labels
            },
        }
