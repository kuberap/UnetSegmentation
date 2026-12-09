import numpy as np
import torch


def binary_dice(pred: torch.Tensor, target_onehot: torch.Tensor, epsilon: float = 1e-6):
    """Compute foreground Dice for binary segmentation.

    Args:
        pred (torch.Tensor): Predicted class indices with shape (1, 1, H, W).
            Values are converted to torch.long before selecting class 1.
        target_onehot (torch.Tensor): One-hot target with shape (1, C, H, W),
            where channel 1 represents foreground and C is at least 2.
        epsilon (float): Smoothing value added to numerator and denominator.

    Returns:
        float: Foreground overlap score using the sum of predicted and target foreground sizes.

    Notes:
        Use batch size 1.
    """
    if pred.dtype != torch.long:
        pred = pred.long()
    pred_mask = (pred == 1).float()  # [B, 1, H, W] float maska pro danou třídu
    target_mask = target_onehot[:, 1, :, :]  # [B, 1, H, W]

    intersection = torch.sum(pred_mask * target_mask)
    union = torch.sum(pred_mask) + torch.sum(target_mask)

    dice = (2. * intersection + epsilon) / (union + epsilon)
    return dice.item()


def binary_jaccard(pred: torch.Tensor, target_onehot: torch.Tensor, epsilon: float = 1e-6):
    """Compute foreground intersection over union (Jaccard) for binary segmentation.

    Args:
        pred (torch.Tensor): Predicted class indices with shape (1, 1, H, W).
            Values are converted to torch.long before selecting class 1.
        target_onehot (torch.Tensor): One-hot target with shape (1, C, H, W),
            where channel 1 represents foreground and C is at least 2.
        epsilon (float): Smoothing value added to numerator and denominator.

    Returns:
        float: Foreground overlap score using the foreground union size.

    Notes:
        Use batch size 1.
    """
    if pred.dtype != torch.long:
        pred = pred.long()
    pred_mask = (pred == 1).float()  # [B, 1, H, W]
    target_mask = target_onehot[:, 1, :, :]  # [B, 1, H, W]

    intersection = torch.sum(pred_mask * target_mask)
    union = torch.sum(pred_mask) + torch.sum(target_mask) - intersection

    jaccard = (intersection + epsilon) / (union + epsilon)
    return jaccard.item()


def dice_per_channel(pred_onehot, target_onehot, epsilon=1e-6):
    """Compute a Dice score for each supplied segmentation channel.

        Args:
            pred_onehot (torch.Tensor): Predicted masks with shape (B, C, H, W).
            target_onehot (torch.Tensor): Target masks with the same shape.
            epsilon (float): Smoothing value added to numerator and denominator.

        Returns:
            list[float]: One score per channel, aggregating over batch and spatial
                dimensions. A channel returns NaN when the sum of prediction
                and target values is below 2 and their intersection is below 2.

        Notes:
            All supplied channels are evaluated. Remove the background channel
            before calling to obtain foreground-only scores.
    """
    C = pred_onehot.shape[1]
    dice_scores = []
    for i in range(C):
        pred_i = pred_onehot[:, i]
        target_i = target_onehot[:, i]
        intersection = torch.sum(pred_i * target_i)
        union = torch.sum(pred_i) + torch.sum(target_i)

        dice = (2. * intersection + epsilon) / (union + epsilon)

        if union < 2 and intersection < 2:
            dice_scores.append(np.nan)
        else:
            dice_scores.append(dice.item())
    return dice_scores


def iou_per_channel(pred_onehot, target_onehot, epsilon=1e-6):
    """Compute intersection over union for each supplied segmentation channel.

        Args:
            pred_onehot (torch.Tensor): Predicted masks with shape (B, C, H, W).
            target_onehot (torch.Tensor): Target masks with the same shape.
            epsilon (float): Smoothing value added to numerator and denominator.

        Returns:
            list[float]: One score per channel, aggregating over batch and spatial
                dimensions. A channel returns NaN when both its foreground union
                and intersection are at most 2.

        Notes:
            All supplied channels are evaluated. Remove the background channel
            before calling to obtain foreground-only scores.
    """
    C = pred_onehot.shape[1]
    iou_scores = []
    for i in range(C):
        pred_i = pred_onehot[:, i]
        target_i = target_onehot[:, i]
        intersection = torch.sum(pred_i * target_i)
        union = torch.sum(pred_i + target_i - pred_i * target_i)
        iou = (intersection + epsilon) / (union + epsilon)
        #print(f"{i}>>{intersection}, {union}, {iou}")
        if union <= 2 and intersection<=2:
            iou_scores.append(np.nan)
        else:
            iou_scores.append(iou.item())
    return iou_scores