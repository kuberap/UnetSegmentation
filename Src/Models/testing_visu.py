import torch
from Src.Utils.metrics import binary_dice, binary_jaccard, dice_per_channel, iou_per_channel
from monai.metrics import DiceMetric, compute_iou
import numpy as np
import pandas as pd
import math
import torch.nn.functional as F
from pathlib import Path
import cv2


#---------------------------------
VIVID_COLORS = {
    1: (  0, 255, 255),
    2: (255,   0, 255),
    3: (255, 255,   0),
    4: (  0, 128, 255),
    5: (255,   0,   0),
    6: (  0,   0, 255),
    7: (  0, 255,   0),
    8: (255, 128,   0),
    9: (128,   0, 255),
    10:(  0, 255, 128),
}

VIVID_COLORS_MULTI = {
    1: (  0, 255, 255),
    2: (255,   0, 255),
    3: (255, 255,   0),
    4: (  0, 128, 255),
    5: (255,   0,   0),
    6: (  0,   0, 255),
    7: (  0, 255,   0),
    8: (255, 128,   0),
    9: (128,   0, 255),
    10:(  0, 255, 128),
}

def rgb_to_bgr(color):
    """Reverse the first and third components of a three-component color.

        Args:
            color (Sequence): Three color components in RGB order.

        Returns:
            tuple: The same color components in BGR order.
    """
    return (color[2], color[1], color[0])

def result_to_images(image_tensor, true_mask_tensor, output_tensor, color=rgb_to_bgr(VIVID_COLORS[1]), alpha=0.5):
    """Create binary prediction and ground-truth visualizations for one image.

    Color pixels assigned to class 1 and blend the predicted and true
    foreground regions with the source image independently.

    Args:
        image_tensor (torch.Tensor): Image with shape (1, 3, H, W), with
            intensities in [0, 1] or [0, 255].
        true_mask_tensor (torch.Tensor): Ground-truth class indices with shape
            (1, 1, H, W).
        output_tensor (torch.Tensor): Predicted class indices with shape
            (1, 1, H, W), rather than model scores.
        color (tuple[int, int, int]): Foreground color assigned before the
            final color-channel swap.
        alpha (float): Foreground color weight used for blending, normally
            between 0 and 1.

    Returns:
        tuple: Source image, colored predicted mask, prediction overlay,
            and ground-truth overlay. All are uint8 arrays with shape
            (H, W, 3), with the first and third channels swapped before return.

    Notes:
        Input tensors must not require gradients.
    """
    
    # print(f">>image_tensor.shape = {image_tensor.shape}")
    # print(f">>output_tensor.shape = {output_tensor.shape}")
    # print(f">>true_mask_tensor.shape = {true_mask_tensor.shape}")
    mask_hat = output_tensor.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)  # → numpy [H, W]
    mask_true = true_mask_tensor.squeeze(0).squeeze(0).cpu().numpy()
    # print(f">>mask_hat.shape = {mask_hat.shape}")
    # print(f">>mask_true.shape = {mask_true.shape}")

    # --- 2) převod obrázku na numpy ---
    # image_tensor je [1,3,H,W] → [H,W,3]
    image = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    # print(f"image.shape: {image.shape}")

    # pokud je obraz v 0–1, převedeme na 0–255
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)

    # --- 3) barevná maska ---
    colored_mask_hat = np.zeros((mask_hat.shape[0], mask_hat.shape[1], 3), dtype=np.uint8)
    # print(f"colored_mask_hat.shape: {colored_mask_hat.shape}")
    colored_mask_hat[mask_hat == 1] = color

    colored_mask_true = np.zeros((mask_hat.shape[0], mask_hat.shape[1], 3), dtype=np.uint8)
    # print(f"colored_mask_true.shape: {colored_mask_true.shape}")
    colored_mask_true[mask_true == 1] = color

    # --- 4) overlay ---
    # místo copy použijeme np.copy, což vždy funguje
    overlay_hat = np.copy(image)
    overlay_hat[mask_hat == 1] = colored_mask_hat[mask_hat == 1]

    overlay_true=np.copy(image)
    overlay_true[mask_true == 1] = colored_mask_true[mask_true == 1]

    blended_hat = cv2.addWeighted(overlay_hat, alpha, image, 1 - alpha, 0)
    blended_true = cv2.addWeighted(overlay_true, alpha, image, 1 - alpha, 0)


    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    blended_hat = cv2.cvtColor(blended_hat, cv2.COLOR_BGR2RGB)
    blended_true = cv2.cvtColor(blended_true, cv2.COLOR_BGR2RGB)
    colored_mask_hat = cv2.cvtColor(colored_mask_hat, cv2.COLOR_BGR2RGB)
    return image, colored_mask_hat, blended_hat, blended_true


def result_to_images_multi(image_tensor, true_mask_tensor, output_tensor, alpha=0.5):
    """Create multiclass prediction and ground-truth visualizations.

    Use channel-wise argmax to obtain class indices. Color foreground
    labels using VIVID_COLORS_MULTI and blend them with the source image.

    Args:
        image_tensor (torch.Tensor): Image with shape (1, 3, H, W), with
            intensities in [0, 1] or [0, 255].
        true_mask_tensor (torch.Tensor): Ground-truth class channels with
            shape (1, C, H, W).
        output_tensor (torch.Tensor): Predicted class channels or scores with
            shape (1, C, H, W).
        alpha (float): Foreground color weight used for blending, normally
            between 0 and 1.

    Returns:
        tuple: Source image, colored predicted mask, prediction overlay,
            and ground-truth overlay. All are uint8 arrays of shape (H, W, 3).

    Notes:
        The implementation colors foreground labels 1 through 7 and performs
        no final RGB/BGR conversion. Use batch size 1 and input tensors that
        do not require gradients.
    """
    
    # print(f">>image_tensor.shape = {image_tensor.shape}")
    # print(f">>output_tensor.shape = {output_tensor.shape}")
    # print(f">>true_mask_tensor.shape = {true_mask_tensor.shape}")

    mask_hat = torch.argmax(output_tensor, dim=1)[0].cpu().numpy()  #output_tensor.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)  # → numpy [H, W]
    mask_true = torch.argmax(true_mask_tensor, dim=1)[0].cpu().numpy() #true_mask_tensor.squeeze(0).squeeze(0).cpu().numpy()

    # print(f">>mask_hat.shape = {mask_hat.shape}")
    # print(f">>mask_true.shape = {mask_true.shape}")

    # --- 2) převod obrázku na numpy ---
    # image_tensor je [1,3,H,W] → [H,W,3]
    image = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    # print(f"image.shape: {image.shape}")

    # pokud je obraz v 0–1, převedeme na 0–255
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)

    # --- 3) barevná maska ---
    H, W = mask_hat.shape
    colored_mask_hat = np.zeros((H, W, 3), dtype=np.uint8)
    colored_mask_true = np.zeros((H, W, 3), dtype=np.uint8)
    #colored_mask_hat = np.zeros((mask_hat.shape[1], mask_hat.shape[2], 3), dtype=np.uint8)

    # print(f"colored_mask_hat.shape: {colored_mask_hat.shape}")
    # print(f"colored_mask_true.shape: {colored_mask_true.shape}")
    for c in range(1,7+1):
        colored_mask_hat[mask_hat==c] = VIVID_COLORS_MULTI[c]
        colored_mask_true[mask_true==c] = VIVID_COLORS_MULTI[c]

    #colored_mask_true = np.zeros((mask_hat.shape[1], mask_hat.shape[2], 3), dtype=np.uint8)




    # --- 4) overlay ---
    # místo copy použijeme np.copy, což vždy funguje
    overlay_hat = np.copy(image)
    overlay_true = np.copy(image)

    overlay_hat[mask_hat>0] = colored_mask_hat[mask_hat>0]
    overlay_true[mask_true>0] = colored_mask_true[mask_true>0]

    blended_hat = cv2.addWeighted(overlay_hat, alpha, image, 1 - alpha, 0)
    blended_true = cv2.addWeighted(overlay_true, alpha, image, 1 - alpha, 0)


    # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # blended_hat = cv2.cvtColor(blended_hat, cv2.COLOR_BGR2RGB)
    # blended_true = cv2.cvtColor(blended_true, cv2.COLOR_BGR2RGB)
    # colored_mask_hat = cv2.cvtColor(colored_mask_hat, cv2.COLOR_BGR2RGB)
    return image, colored_mask_hat, blended_hat, blended_true

#---------------------------------

def testing_loop_visu(model, dataset,files,image_output_path, check_EPS=1e-3):
    """Evaluate binary segmentation and save prediction visualizations.

        Run inference without gradient tracking. Compare custom Dice and IoU
        with MONAI scores, and save the image, predicted mask, prediction
        overlay, and ground-truth overlay as PNG files.

        Args:
            model (torch.nn.Module): Binary segmentation model returning scores
                with shape (1, 2, H, W).
            dataset (Iterable): Ordered batches of one image and its one-hot mask.
            files (Sequence[str]): Image names matching the iteration order.
            image_output_path (str): Existing destination directory for PNG files.
            check_EPS (float): Strict upper bound on absolute custom/MONAI metric
                differences when neither MONAI score is NaN.

        Returns:
            pandas.DataFrame: Image names and custom and MONAI Dice and IoU scores.

        Raises:
            AssertionError: If a checked metric difference is not below check_EPS.

        Notes:
            Use batch size 1. NaN MONAI scores are printed and stored without
            asserting agreement. Inference uses CUDA when available, otherwise
            CPU. The model remains in evaluation mode afterward.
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
            # ---- image output for visual check
            image_file_name= files[idx]
            file_name=Path(image_file_name).stem


            image, colored_mask_hat, blended_hat, blended_true = result_to_images(inputs, torch.argmax(labels, dim=1, keepdim=True), outputs, )
            cv2.imwrite(f"{image_output_path}/{file_name}_image.png", image)
            cv2.imwrite(f"{image_output_path}/{file_name}_maskhat.png", colored_mask_hat)
            cv2.imwrite(f"{image_output_path}/{file_name}_blended_hat.png", blended_hat)
            cv2.imwrite(f"{image_output_path}/{file_name}_blended_true.png", blended_true)


            idx+= 1

            # if idx > 1:
            #   break

    return pd.DataFrame(results)



def testing_loop_multiclass_visu(model, dataset,files,image_output_path, check_EPS=1e-3, classes=7, visu=True):
    """Evaluate multiclass segmentation and optionally save visualizations.

        Convert predictions to one-hot masks and compute MONAI foreground
        Dice, IoU, and their NaN-aware means. Custom scores are computed
        internally but are not included in the returned table.

        Args:
            model (torch.nn.Module): Model returning one score channel per class.
            dataset (Iterable): Ordered batches of one image and its one-hot mask.
            files (Sequence[str]): Image names matching the iteration order.
            image_output_path (str): Existing PNG destination directory, used
                when visu is True.
            check_EPS (float): Retained comparison tolerance; currently unused.
            classes (int): Number of classes, including background class 0.
            visu (bool): Whether to save the image, predicted mask, prediction
                overlay, and ground-truth overlay.

        Returns:
            pandas.DataFrame: Image names, foreground mean scores, and per-class
                Dice and IoU. Class-column suffix 0 corresponds to label 1,
                suffix 1 to label 2, and so on.

        Notes:
            Use batch size 1. Visualization uses the fixed palette implemented
            by result_to_images_multi. Inference uses CUDA when available,
            otherwise CPU. The model remains in evaluation mode afterward.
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

                # ---- image output for visual check
            if visu:
                image_file_name = files[idx]
                file_name = Path(image_file_name).stem

                image, colored_mask_hat, blended_hat, blended_true = result_to_images_multi(inputs,
                                                                    labels,pred_onehot, )
                cv2.imwrite(f"{image_output_path}/{file_name}_image_multi.png", image)
                cv2.imwrite(f"{image_output_path}/{file_name}_maskhat_multi.png", colored_mask_hat)
                cv2.imwrite(f"{image_output_path}/{file_name}_blended_hat_multi.png", blended_hat)
                cv2.imwrite(f"{image_output_path}/{file_name}_blended_true_multi.png", blended_true)

            idx+= 1

    return pd.DataFrame(results)






