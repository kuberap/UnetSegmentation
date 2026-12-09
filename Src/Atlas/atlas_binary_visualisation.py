import numpy as np
import os
import sys
from pathlib import Path

from tensorboard.summary.v1 import image_pb

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from monai.losses import DiceLoss
from monai.networks.nets import UNet
from Src.Models.training import load_model
from Src.Models.testing import testing_loop
from Src.Utils.data_utils import get_split_files
from Src.Utils.replicability import set_seed, make_worker_seed_fn, get_generator
from Src.Atlas.atlas_dataset import AtlasDataset
from Src.Atlas.atlas_model import get_train_transformation_with_heqv_rp, get_test_transformation_with_heqv_rp, \
    get_train_transformation  # tuto transformaci budu pouzivat

import torch
from torch.utils.data import  DataLoader
import cv2

"""Legacy segmentation experiment using crop-or-pad preprocessing.
"""

#---------------general configuration-------------------
MAX_FILES = 100# 00 # pocet souboru pro testovani
config = {}
config["NAME"] = f"Atlas-heqv-10000" # jmeno modelu heqv nebo bez
config["NUM_CLASSES"]=2
config["BINARY"]=True # pokud je True, tak se upravi labely na 0,1 (0 = pozadí, 1 = objekt) v datasetu
config["MAX_EPOCHS"]=600 # pak asi 600
config["LR"] = 1e-2
config["TRAIN_BATCH_SIZE"] = 1 #32 #pro vypis vysledku za kazdy soubor
config["TEST_BATCH_SIZE"] =  1 #32
config["TRAIN"] = False
config["LOAD_TRAINED_MODEL"] = f"../../Models/{config['NAME']}"
config["SAVE_EPOCH"] = 50
config["MIN_VAL_DICE"] = 0.65
config["SEED"]= 42 # seed pro replicabilitu
config["HEQV"] = True # pouziti Histogram Equalization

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

import torch
import torch.nn.functional as F
import numpy as np
import cv2

def onehot_to_images(outputs, image_tensor, color=(0,255,255), alpha=0.5):
    """Create a foreground mask and overlay from binary segmentation scores.

    Apply softmax and argmax to obtain predicted class indices. Color
    pixels assigned to foreground class 1 and blend them with the image.

    Args:
        outputs (torch.Tensor): Model scores with shape (1, 2, H, W).
        image_tensor (torch.Tensor): Image with shape (1, 3, H, W), with
            intensities in [0, 1] or [0, 255].
        color (tuple[int, int, int]): Foreground color assigned directly
            in the input image's channel order.
        alpha (float): Foreground color weight used for blending, normally
            between 0 and 1.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: Source image,
            colored foreground mask, and blended overlay. Each array has
            shape (H, W, 3) and dtype uint8.

    Notes:
        The returned source image and colored mask have their first and
        third channels swapped. The overlay retains the input channel order.
        Input tensors must not require gradients.
    """

    # --- 1) převod predikce na masku ---
    pred_classes = torch.argmax(torch.softmax(outputs, dim=1), dim=1)   # [1, H, W]
    mask = pred_classes.squeeze(0).cpu().numpy().astype(np.uint8)       # → numpy [H, W]

    # --- 2) převod obrázku na numpy ---
    # image_tensor je [1,3,H,W] → [H,W,3]
    image = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

    # pokud je obraz v 0–1, převedeme na 0–255
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)

    # --- 3) barevná maska ---
    colored_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    colored_mask[mask == 1] = color  # jen obratle, pozadí černé


    overlay = np.copy(image)
    overlay[mask == 1] = colored_mask[mask == 1]

    blended = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    colored_mask = cv2.cvtColor(colored_mask, cv2.COLOR_BGR2RGB)
    return image, colored_mask, blended

def concat_horizontal(img_paths):
    """Read images, match their heights, and concatenate them horizontally.

        Each image is resized to the largest input height while preserving
        its aspect ratio. Images remain in OpenCV's BGR channel order.

        Args:
            img_paths (Sequence[str]): Nonempty sequence of readable image paths,
                listed in the desired left-to-right order.

        Returns:
            numpy.ndarray: Horizontally concatenated BGR image.
    """
    imgs = [cv2.imread(p) for p in img_paths]
    heights = [img.shape[0] for img in imgs]
    max_h = max(heights)

    # přepočítání výšky bez změny poměru stran
    resized = [
        cv2.resize(img, (int(img.shape[1] * max_h / img.shape[0]), max_h))
        for img in imgs
    ]

    return np.hstack(resized)

if __name__=="__main__":
   # set seed pro replicabilitu
   set_seed(config["SEED"]) # nastaveni seed pro replicabilitu
   worker_init_fn = make_worker_seed_fn(config["SEED"])
   seeded_generator = get_generator(config["SEED"])
   #==========================
   print("Atlas segmentation model")
   data_path = "../../../data_Atlas-vertebra"
   folds_path = f"../../../Data-gauss-kaskada/Atlas_vertebra_folds"
   images_path = os.path.join(data_path, "datasets-PNG")
   labels_path = os.path.join(data_path, "datasets-NPY")
   images_output_path = "../../../Visualisation_cascade/Atlas"
   os.makedirs(images_path, exist_ok=True)

   folds= get_split_files(images_path=images_path,
                          labels_path=labels_path,
                          folds_path=folds_path,
                          dataset_name="atlas_vertebra", max_files=MAX_FILES)
   for fold_id, fold in enumerate(folds):
      image_fold_path = f"{images_output_path}/fold_{fold_id}"
      os.makedirs(image_fold_path, exist_ok=True) # create fold dir if not exists
      print(f"Fold {fold_id}")
  #   print(f"Train images: {len(fold['train']['image_name'])}")
  #    print(f"Train labels: {len(fold['train']['label_name'])}")
  #    print(f"Val images: {len(fold['val']['image_name'])}")
  #    print(f"Val labels: {len(fold['val']['label_name'])}")
      if config["HEQV"]:
         train_transformation = get_train_transformation_with_heqv_rp()
         val_transformation = get_train_transformation_with_heqv_rp()
      else:
        #TODO
        raise NotImplemented("Use HEQV")
         # train_transformation = get_train_transformation()
         # val_transformation = get_train_transformation()
      train_dataset=AtlasDataset(images=fold['train']['image_path'],
                                masks=fold['train']['label_path'],
                                classes=config["NUM_CLASSES"],
                                image_transform=train_transformation,
                                 binary=config["BINARY"],)
      train_loader = DataLoader(train_dataset,
                                batch_size=config["TRAIN_BATCH_SIZE"],
                                shuffle=False,
                                num_workers=1,
                                pin_memory=torch.cuda.is_available(),
                                worker_init_fn=worker_init_fn,
                                generator=seeded_generator
                                )

      test_dataset=AtlasDataset(images=fold['val']['image_path'],
                               masks=fold['val']['label_path'],
                               classes=config["NUM_CLASSES"],
                               image_transform=val_transformation,
                                binary=config["BINARY"],)
      test_loader = DataLoader(test_dataset,
                                 batch_size=config["TEST_BATCH_SIZE"],
                                 shuffle=False,
                                 num_workers=1,
                                 pin_memory=torch.cuda.is_available(),
                                 worker_init_fn=worker_init_fn,
                                 generator=seeded_generator
                               )

      device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

      model = UNet(
          spatial_dims=2,  # Pro 2D segmentaci
          in_channels=3,  # Počet kanálů vstupního obrázku (RGB = 3)
          out_channels=config["NUM_CLASSES"],  # Počet tříd
          channels=(16, 32, 64, 128, 256),  # Počet kanálů v jednotlivých vrstvách
          strides=(2, 2, 2, 2),  # Stride pro downsampling
          num_res_units=2  # Počet reziduálních bloků
      ).to(device)
      optimizer = torch.optim.Adam(model.parameters(), config["LR"])

      try:
           model, optimizer, epoch = load_model(model, optimizer=optimizer,
                                                   filepath=f"{config['LOAD_TRAINED_MODEL']}-fold-{fold_id}-final.pth",
                                                   device=device)
           model.to(device)
           model.eval()
           with torch.no_grad():
               idx = 0
               for image, label in train_loader:
                  image_full_name = fold['train']['image_path'][idx]
                  image_name = Path(image_full_name).stem
                  print(f":::{image_name}>>>{Path(image_name).stem}")
                  image_gpu, label_gpu = image.to(device), label.to(device)
                  outputs = model(image_gpu)
                  print(f"input shape {image_gpu.shape}")
                  print(f"output shape {outputs.shape}")
                  print(f"label shape {label.shape}")
                  #TODO zatim ukladam jen image
                  #TODO dodelat po nauceni modelu
                  image, colored_mask, overlay = onehot_to_images(outputs, image)
                  # combined = concat_horizontal([image, colored_mask, overlay])
                  print(f"::::{image_fold_path}/c-{image_name}.png")
                  cv2.imwrite(f"{image_fold_path}/train-rp-{image_name}.png", image)


                  idx += 1

                  if idx > 5:
                      break


      except Exception as e:
          print(f"Data visualisation failed: {e}")









