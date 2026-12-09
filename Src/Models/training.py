import torch
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
from monai.metrics import DiceMetric, MeanIoU



def save_model(model, optimizer, epoch, filepath="../Models-rp/model.pth"):
    """Save the model state, optimizer state, and epoch in a checkpoint.

        Args:
            model (torch.nn.Module): Model whose state dictionary is saved.
            optimizer (torch.optim.Optimizer): Optimizer whose state is saved.
            epoch (int): Epoch value to store in the checkpoint.
            filepath (str): Destination checkpoint path. Its parent directory
                must already exist.

        Notes:
            The checkpoint contains "epoch", "model_state_dict", and
            "optimizer_state_dict". An existing destination file is overwritten.
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(checkpoint, filepath)
    print(f"Save model to: {filepath}")

def load_model(model, optimizer, filepath="model.pth", device="cuda"):
    """Restore model and optimizer states from a checkpoint.

        Args:
            model (torch.nn.Module): Existing model with an architecture compatible
                with the saved model state. Modified in place.
            optimizer (torch.optim.Optimizer): Existing optimizer compatible with
                the saved optimizer state. Modified in place.
            filepath (str): Path to a checkpoint created by save_model.
            device (str or torch.device): Device used to map checkpoint tensors
                during loading.

        Returns:
            tuple: Updated model, updated optimizer, and stored epoch value.

        Notes:
            The device argument controls checkpoint loading; this function does
            not call model.to(device).
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    
    return model, optimizer, epoch

def training_loop(model, loss_function, optimizer, train_loader, val_loader, config, lrconfig, fold_id, start_epoch=0):
    """Train and validate one fold, logging metrics and saving checkpoints.

        Iterate from start_epoch up to, but excluding, config["MAX_EPOCHS"].
        Log training loss, training Dice, validation Dice, and learning rate
        to TensorBoard. Save periodic checkpoints and the best validation
        checkpoint when its Dice exceeds config["MIN_VAL_DICE"].

        Args:
            model (torch.nn.Module): Model already placed on CUDA when available,
                or otherwise on the CPU. Updated in place.
            loss_function (Callable): Loss accepting model outputs and labels.
            optimizer (torch.optim.Optimizer): Optimizer used for training.
            train_loader (Iterable): Nonempty iterable of image-label batches.
            val_loader (Iterable): Nonempty iterable of validation batches.
            config (dict): Settings containing "NAME", "MAX_EPOCHS", "SAVE_EPOCH",
                and "MIN_VAL_DICE".
            lrconfig (dict): Scheduler settings. "LRReduceOnPlato" selects
                ReduceLROnPlateau with "LR_RATIO" and "LR_PATIENCE"; otherwise
                use CosineAnnealingWarmRestarts with "T0", "T_MULT", and "ETA_MIN".
            fold_id (int): Fold identifier used in log and checkpoint names.
            start_epoch (int): First epoch index processed by this call.

        Notes:
            Logs are written to ./Runs and checkpoints to ./Models-rp.
            The checkpoint directory must already exist.
            DiceMetric receives argmax class maps and the supplied labels, with
            include_background=True. The scheduler is stepped with the epoch
            value in both scheduler branches. Scheduler state and best validation
            Dice are initialized anew for each call.
    """
    min_val_dice=config["MIN_VAL_DICE"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    writer = SummaryWriter(f'./Runs/{config["NAME"]}-fold-{fold_id}')
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    if lrconfig["LRReduceOnPlato"]:
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=lrconfig["LR_RATIO"], patience=lrconfig["LR_PATIENCE"])
    else:
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=lrconfig["T0"], T_mult=lrconfig["T_MULT"], eta_min=lrconfig["ETA_MIN"])

    best_val_dice = 0.0
    for epoch in range(start_epoch, config["MAX_EPOCHS"]):
        # trénovaní přes batche
        model.train()
        epoch_loss = 0
        total_batches = 0
        for batch_data in train_loader:
            inputs, labels = batch_data[0].to(device), batch_data[1].to(device)
            # print(f"Batch input data shape: {inputs.shape}")
            # print(f"Batch label data shape: {labels.shape}")
            # # krok optimizeru nad batchem
            optimizer.zero_grad()
            outputs = model(inputs)
            # print(f"Model shape output: {outputs.shape}")
            loss = loss_function(outputs, labels)
            epoch_loss += loss.item()
            # Výpočet Dice koeficientu
            # Musí se převést výstup modelu na predikce (argmax)
            outputs = torch.argmax(torch.softmax(outputs, dim=1), dim=1, keepdim=True)

            # print("-----")
            # print(outputs[0,:3,:3])

            dice_metric(outputs, labels)  # Aktualizace Dice metriky
            loss.backward()
            optimizer.step()
            total_batches += 1

        train_epoch_dice = dice_metric.aggregate().item()
        dice_metric.reset()
        epoch_loss /= total_batches
        scheduler.step(epoch)
        current_lr = scheduler.get_last_lr()[0]
        writer.add_scalar("Loss/train", epoch_loss, epoch)
        writer.add_scalar("Dice/train", train_epoch_dice, epoch)
        writer.add_scalar("LR", current_lr, epoch)
        if epoch % config["SAVE_EPOCH"] == 0:
            save_model(model, optimizer, epoch, filepath=f"./Models-rp/{config['NAME']}-epoch-{epoch}-fold-{fold_id}.pth")

        # Validace
        model.eval()
        epoch_val_dice = 0.0
        total_val_batches = 0

        with torch.no_grad():  # Neprovádí zpětnou propagaci
            for inputs, labels in val_loader:  # val_loader je validační data
                # Převod na zařízení (GPU, CPU)
                inputs, labels = inputs.to(device), labels.to(device)
                # Predikce modelu
                outputs = model(inputs)
                # Výpočet Dice koeficientu
                # Musí se převést výstup modelu na predikce (argmax)
                outputs = torch.argmax(torch.softmax(outputs, dim=1), dim=1, keepdim=True)
                dice_metric(outputs, labels)  # Aktualizace Dice metriky
                total_val_batches += 1
        # Sčítání metrik pro validační část
        epoch_val_dice += dice_metric.aggregate().item()
        if epoch_val_dice > best_val_dice and epoch_val_dice > min_val_dice :
            best_val_dice = epoch_val_dice
            save_model(model, optimizer, epoch, filepath=f"./Models-rp/{config['NAME']}-fold-{fold_id}-best.pth")
        writer.add_scalar("Dice/val", epoch_val_dice, epoch)
        dice_metric.reset()
        print(f"Epoch {epoch}: Loss: {epoch_loss:.4f}, Train DICE: {train_epoch_dice:.6f}, Val DICE: {epoch_val_dice:.6f}, LR: {current_lr:.6f}")
    writer.close()

