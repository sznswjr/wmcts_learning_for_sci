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
    epsilon: float = 1e-3
) -> torch.Tensor:
    if weight == None:
        weight = torch.Tensor.new_ones(input.size(1))
    weight = weight / weight.sum() # 归一化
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
    cost_matrix: torch.Tensor,           # cost values, shape: [batch_size, num_classes]
    reduction: str = "mean"
) -> torch.Tensor:
    
    log_prob = F.log_softmax(input, dim=1)
    predicted_class = torch.argmax(log_prob, dim=1)
    match = (predicted_class == target).int()   # 1 for matches, 0 for non-matches
    z = 2 * match - 1

    rk_xn = F.softmax(input, dim=1)

    cnk = cost_matrix[target]

    inner_expr = z * (rk_xn - cnk)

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
