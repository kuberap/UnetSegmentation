import torch
from Src.Utils.metrics import binary_dice, binary_jaccard, dice_per_channel, iou_per_channel
from monai.metrics import DiceMetric, compute_iou
import numpy as np
import pandas as pd
import math
import torch.nn.functional as F

def testing_loop(model, dataset,files, check_EPS=1e-3):
    """Evaluate binary segmentation and compare custom metrics with MONAI.

        Move the model to CUDA when available, or otherwise to the CPU, and
        run inference in evaluation mode without gradient tracking.

        Args:
            model (torch.nn.Module): Binary segmentation model returning scores
                with shape (1, 2, H, W).
            dataset (Iterable): Ordered batches of one image and its one-hot mask.
            files (Sequence[str]): Image names matching the iteration order.
            check_EPS (float): Strict upper bound on the absolute differences
                between custom and MONAI Dice and IoU scores.

        Returns:
            pandas.DataFrame: One row per image, with columns "image_name",
                "dice", "iou", "monai_dice", and "monai_iou".

        Raises:
            AssertionError: If either metric difference is not below check_EPS,
                provided neither MONAI score is NaN.

        Notes:
            Use batch size 1. NaN MONAI scores are printed and stored without
            asserting agreement. The model remains in evaluation mode afterward.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metric = DiceMetric(include_background=True, reduction="mean")
    model.to(device)
    model.eval()

    results = {"image_name": [], "dice": [], "iou": [], "monai_dice": [], "monai_iou": []}
    with torch.no_grad():
        idx = 0
        for inputs, labels in dataset:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            outputs = torch.argmax(torch.softmax(outputs, dim=1), dim=1, keepdim=True)
            r1_dice = binary_dice(outputs, labels) # use custom metric
            r2_dice = metric(outputs, labels).item() # use MONAI metric
            r1_iou = binary_jaccard(outputs, labels)
            r2_iou = compute_iou(y_pred=outputs, y=labels, include_background=False).item()
            if math.isnan(r2_dice) or math.isnan(r2_iou):
                print(
                    f"File: {files[idx]}, Dice: {r1_dice:.4f}, IOU: {r1_iou:.4f}, MONAI Dice: {r2_dice:.4f}, MONAI IOU: {r2_iou:.4f}")
            else:
                assert np.abs(
                    r1_dice - r2_dice) < check_EPS, "Custom metric and MONAI metric do not match! Check implementation or EPS value."
                assert np.abs(r1_iou - r2_iou) < check_EPS, "Custom IOU and MONAI IOU do not match! Check implementation or EPS value."

            results["image_name"].append(files[idx])
            results["dice"].append(r1_dice)
            results["iou"].append(r1_iou)
            results["monai_dice"].append(r2_dice)
            results["monai_iou"].append(r2_iou)
            idx+= 1
    return pd.DataFrame(results)



def testing_loop_multiclass(model, dataset,files, check_EPS=1e-3, classes=7):
    """Evaluate multiclass segmentation and export foreground Dice and IoU.

        Convert model predictions to one-hot masks. Compute MONAI scores for
        foreground classes and their NaN-aware means. Custom scores are also
        computed internally but are not included in the returned table.

        Args:
            model (torch.nn.Module): Model returning one score channel per class.
            dataset (Iterable): Ordered batches of one image and its one-hot mask.
            files (Sequence[str]): Image names matching the iteration order.
            check_EPS (float): Retained comparison tolerance; currently unused.
            classes (int): Number of classes, including background class 0.

        Returns:
            pandas.DataFrame: Image names, foreground mean scores, and per-class
                Dice and IoU. Columns "dice_class_0" and "iou_class_0" refer to
                foreground label 1; the remaining columns follow the same offset.

        Notes:
            Use batch size 1. Inference uses CUDA when available, otherwise CPU.
            The model remains in evaluation mode afterward.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metric_dice = DiceMetric(include_background=True, reduction="none")

    model.to(device)
    model.eval()

    results = {"image_name": [], "dice_mean": [], "iou_mean": []}
    for c in range(0,classes-1):
        results[f"dice_class_{c}"] = []
        results[f"iou_class_{c}"] = []

    with torch.no_grad():
        idx = 0
        for inputs, labels in dataset:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            #print(f"Output shape: {outputs.shape}, Labels shape: {labels.shape}")
            pred_classes = torch.argmax(torch.softmax(outputs, dim=1), dim=1)
            pred_onehot = F.one_hot(pred_classes, num_classes=classes).permute(0, 3, 1, 2).float()

            r1_dice_channels = dice_per_channel(pred_onehot[:,1:,:,:], labels[:,1:,:,:]) # nebrat background
            r1_dice_mean= np.nanmean(r1_dice_channels)
            # MONAI Dice per class
            metric_dice.reset()
            r2_dice_channels = metric_dice(pred_onehot, labels).tolist()[0][1:]  # Ignorovat background
            r2_dice_mean = np.nanmean(r2_dice_channels)
            #IOU per class

            r1_iou_channels = iou_per_channel(pred_onehot[:,1:,:,:], labels[:,1:,:,:])
            r1_iou_mean = np.nanmean(r1_iou_channels)
            r2_iou_channels = compute_iou(y_pred=pred_onehot[:,1:,:,:], y=labels[:,1:,:,:], include_background=True).tolist()[0][:]  # Ignorovat background
            r2_iou_mean= np.nanmean(r2_iou_channels)

            if math.isnan(r2_dice_mean) or math.isnan(r2_iou_mean):
                print(
                    f"File: {files[idx]}, Dice: {r1_dice_mean:.4f}, IOU: {r1_iou_mean:.4f}, MONAI Dice: {r2_dice_mean:.4f}, MONAI IOU: {r2_iou_mean:.4f}")
            # else:
            #    if np.abs(r1_dice_mean - r2_dice_mean) > check_EPS or np.abs(r1_iou_mean - r2_iou_mean) > check_EPS:
            #     print(f"File: {files[idx]}")
            #     print(f"r1_dice: {r1_dice_mean:.4f}\tmonai_dice: {r2_dice_mean:.4f}")
            #     print(f"Dice per channel: {r1_dice_channels}")
            #     print(f"monai per channel: {r2_dice_channels}")
            #     print(f"r1_iou: {r1_iou_mean:.4f}\tmonai_iou: {r2_iou_mean:.4f}")
            #     print(f"IOU per channel: {r1_iou_channels}")
            #     print(f"monai per channel: {r2_iou_channels}")
            #     print("*"*50)
            #     exit(-1)

            results["image_name"].append(files[idx])
            results["dice_mean"].append(r2_dice_mean)
            results["iou_mean"].append(r2_iou_mean)
            #results["monai_dice"].append(r2_dice_mean)
            #results["monai_iou"].append(r2_iou_mean)
            for c in range(0, classes-1):
                results[f"dice_class_{c}"].append(r2_dice_channels[c])
                results[f"iou_class_{c}"].append(r2_iou_channels[c])


            # print(f"File: {files[idx]}")
            # print(f"r1_dice: {r1_dice_mean:.4f}\tmonai_dice: {r2_dice_mean:.4f}")
            # print(f"Dice per channel: {r1_dice_channels}")
            # print(f"monai per channel: {r2_dice_channels}")
            # print(f"r1_iou: {r1_iou_mean:.4f}\tmonai_iou: {r2_iou_mean:.4f}")
            # print(f"IOU per channel: {r1_iou_channels}")
            # print(f"monai per channel: {r2_iou_channels}")
            # print("*"*50)


            idx+= 1

    return pd.DataFrame(results)






