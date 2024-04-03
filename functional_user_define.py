from typing import Callable, List, Optional, Tuple
import math
import warnings

import torch
from torch import _VF
from torch._C import _infer_size, _add_docstr
from torch._torch_docs import reproducibility_notes, tf32_notes

from torch._jit_internal import boolean_dispatch, _overload, BroadcastingList1, BroadcastingList2, BroadcastingList3
from torch.overrides import (
    has_torch_function, has_torch_function_unary, has_torch_function_variadic,
    handle_torch_function)
from torch.nn import _reduction as _Reduction
from torch.nn import grad  # noqa: F401
from torch.nn.modules import utils
from torch.nn.modules.utils import _single, _pair, _triple, _list_with_default

import torch.nn.functional as F

def custom_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    epsilon: float = 1e-3,
    delta: float = 1.0
) -> torch.Tensor:
    if weight == None:
        weight = torch.Tensor.new_ones(input.size(1))
    weight = weight / weight.sum() # 归一化
    weight = weight * delta # 乘以修正值
    weight_2d = weight.unsqueeze(0)  # 首先将其转为 [1, num_classes]
    weight_2d = weight_2d.expand(input.size(0), -1)  # 然后扩展到 [batch_size, num_classes]
    # Calculate log probabilities
    log_prob = F.log_softmax(input, dim=1)

    # Implement label smoothing if required
    if label_smoothing > 0:
        n_class = input.size(1)
        smoothed_targets = torch.full_like(log_prob, fill_value=label_smoothing / (n_class - 1))
        smoothed_targets.scatter_(1, target.unsqueeze(-1), 1.0 - label_smoothing)
    else:
        smoothed_targets = F.one_hot(target, num_classes=input.size(1)).float()

    # loss = torch.sum(-smoothed_targets * log_prob, dim=1)

    # new cross_entropy
    # epsilon = epsilon
    prob = F.softmax(input, dim=1)
    adjusted_value = torch.where((1 - prob) > epsilon, 1 - prob, epsilon * torch.ones_like(prob))
    loss = -smoothed_targets * (log_prob - weight_2d * torch.log(adjusted_value))
    loss = torch.sum(loss, dim=1)


    # Handle weights if provided
    # if weight is not None:
    #     loss *= weight[target]

    # Handle ignore_index
    if ignore_index != -100:
        mask = (target != ignore_index)
        loss = loss * mask.float()

    # Apply reduction method
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    elif reduction == "none":
        return loss
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")


def sosr_loss(
    input: torch.Tensor,       # raw predictions, shape: [batch_size, num_classes]
    target: torch.Tensor,      # true labels, shape: [batch_size]
    reduction: str = "mean",
    weight: Optional[torch.Tensor] = None
) -> torch.Tensor:
    
    device = input.device  # 获取input的设备

    if weight == None:
        weight = torch.Tensor.new_ones(input.size(1))
    weight += 1
    weight = weight / weight.sum() # 归一化
    
    # 获取batch_size和num_classes
    batch_size = target.size(0)
    num_classes = weight.size(0)

     # 初始化代价矩阵c为全1的矩阵
    c = torch.ones((batch_size, num_classes), device=device)
    c_softmax = F.log_softmax(c, dim=1)
    
    # 用广播机制计算代价矩阵c中的每个元素
    for i in range(batch_size):
        class_idx = target[i].item()
        ratio = weight[class_idx] / weight
        c[i] = torch.where(ratio > 1, ratio, c[i])
        c[i, class_idx] = 0  # 将target对应的分类的代价设为0
    
    # softmax后的input
    log_prob = F.log_softmax(input, dim=1)


    # 创建一个形状为 [batch_size, num_classes] 的全为 -1 的张量
    z = torch.full_like(input, -1, device=device)

    # 使用 target 中的索引将 match 中相应的位置设为 1
    batch_indices = torch.arange(z.size(0))
    z[batch_indices, target] = 1

    inner_expr = z * (log_prob - c_softmax)

    delta = torch.log(1 + torch.exp(inner_expr))
    
    # Compute the SOSR loss
    loss = delta.sum(dim=1)

    # Apply reduction method
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    elif reduction == "none":
        return loss
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")
