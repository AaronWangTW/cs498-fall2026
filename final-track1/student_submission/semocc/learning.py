"""Reference supervision and metrics for the fixed three-view benchmark."""

import numpy as np
import torch
from torch.nn import functional as F


def class_weights_from_histogram(histogram, maximum=5.0):
    """Inverse square-root frequency; absent classes get zero; normalize twice."""
    # BEGIN YOUR CODE: class_weights_from_histogram
    histogram = torch.as_tensor(histogram, dtype=torch.float32) # just to get rid of stupid Pylance/type-check error (ok it useful often but GOD DAMN)
    present = histogram > 0
    # absent classes get zero
    weights = torch.zeros_like(histogram)
    # Inverse square-root frequency
    weights[present] = torch.rsqrt(histogram[present])
    # normalize twice
    # "normalize their weights to mean one, clip to maximum, then normalize present weights to mean one again."
    weights[present] /= weights[present].mean()
    weights[present] = weights[present].clamp(max=maximum)
    weights[present] /= weights[present].mean()
    return weights
    # END YOUR CODE


def completion_loss(
    logits,
    labels,
    completion_mask,
    output_mask,
    *,
    class_weights=None,
    occupancy_loss_weight=0.25,
    observed_consistency_weight=0.1,
):
    """Return (differentiable scalar, detached semantic/occupancy/observed values).

    Logits [B,10,Z,Y,X], labels/masks [B,Z,Y,X]; label -1 is ignored.
    Consistency is measured on output & ~completion; only completion is ranked.
    An empty completion mask contributes differentiable zero to its two terms.
    """
    # BEGIN YOUR CODE: completion_loss
    # Cross entropy uses class weights, ignore_index=-1, and reduction="none".
    semantic_cross_entropy = F.cross_entropy(
        logits,
        labels,
        weight=class_weights,
        ignore_index=-1,
        reduction="none"
    )
    # For any empty loss domain, return a differentiable zero term rather than taking an empty mean.
    semantic_mask = completion_mask & (labels >= 0) # has value for both prediction and GT
    if semantic_mask.any():
        semantic_loss = semantic_cross_entropy[semantic_mask].mean()
    else:
        semantic_loss = logits.sum() * 0
    #  The binary occupied logit is log P9 c=1 e ℓc − ℓ0; its target is y > 0. (look at handout, copied equation's fucked)
    occupied_logit = torch.logsumexp(logits[:, 1:], dim=1) - logits[:, 0] #convenient logsumexp function :)
    occupied_target = (labels > 0).float()
    occupancy_cross_entropy = F.binary_cross_entropy_with_logits(
        occupied_logit,
        occupied_target,
        reduction="none",
    )
    # For any empty loss domain, return a differentiable zero term rather than taking an empty mean.
    if semantic_mask.any():
        occupancy_loss = occupancy_cross_entropy[semantic_mask].mean()
    else:
        occupancy_loss = logits.sum() * 0
    # Consistency uses output_mask & ~completion_mask & (labels >= 0). 
    consistency_mask = output_mask & ~completion_mask & (labels >= 0)
    if consistency_mask.any():
        observed_loss = semantic_cross_entropy[consistency_mask].mean()
    else:
        observed_loss = logits.sum() * 0
    # follow final loss equation
    total_loss = (
        semantic_loss
        + occupancy_loss_weight * occupancy_loss
        + observed_consistency_weight * observed_loss
    )
    # Return the total scalar and detached values named semantic, occupancy, and observed.
    return total_loss, {
        "semantic": semantic_loss.detach().item(),
        "occupancy": occupancy_loss.detach().item(),
        "observed": observed_loss.detach().item(),
    }
    # END YOUR CODE


def metrics_from_confusion(confusion):
    """Compute target-present class mIoU (including free), accuracy and occupied IoU.

    Confusion is [target,prediction]. Pool samples WITHIN a house before calling;
    arithmetic-mean the resulting house scores, not sample scores, afterwards.
    """
    # BEGIN YOUR CODE: metrics_from_confusion
    confusion = torch.as_tensor(confusion, dtype=torch.float32)
    diag = torch.diag(confusion)
    target_sum = torch.sum(confusion,dim=1)
    prediction_sum = torch.sum(confusion,dim=0)
    # support is just target sum
    support = target_sum
    # calculate IoU
    union = prediction_sum+target_sum-diag
    # For zero class union, return class IoU zero. 
    iou = torch.where(
        union > 0,
        diag / union.clamp(min=1),
        torch.zeros_like(union),
    )
    #  Average only over classes with nonzero target support, including free.
    present = support > 0
    #  A zero-total confusion matrix gives zero accuracy and mean IoU;
    mean_iou = iou[present].mean() if present.any() else 0
    # Accuracy is total diagonal over total count
    total = torch.sum(confusion)
    accuracy = diag.sum() / total if total > 0 else 0
    # Occupied IoU combines classes 1-9 into one occupied category, regardless of semantic agreement.
    occupied_tp = confusion[1:, 1:].sum() # just everything that is occurpied
    occupied_fp = confusion[0, 1:].sum() # marked occupied but actually not
    occupied_fn = confusion[1:, 0].sum() # marked not occupied but actually yes
    occupied_union = occupied_tp + occupied_fp + occupied_fn
    occupied_iou = (
        occupied_tp / occupied_union
        if occupied_union > 0
        else 0
    )
    return dict(
        completion_accuracy=accuracy,
        completion_mean_iou=mean_iou,
        completion_occupied_iou=occupied_iou,
        class_iou=iou.tolist(),
        class_support=support.tolist(),
    ) # apparently normal python list is desired based on the tests
    # END YOUR CODE
