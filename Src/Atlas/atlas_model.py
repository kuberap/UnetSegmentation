import numpy as np
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from monai.losses import DiceLoss
from monai.networks.nets import UNet
from Src.Models.training import load_model, training_loop, save_model
from Src.Utils.data_utils import get_split_files
from Src.Utils.replicability import set_seed, make_worker_seed_fn, get_generator
from Src.Atlas.atlas_dataset import AtlasDataset
from Src.Utils.image_utils import HistogramEqualizationd

import torch
from torch.utils.data import  DataLoader

from monai.transforms import (
    Compose, ScaleIntensityd, RandFlipd,
    RandRotate90d, RandZoomd, RandGaussianNoised, ResizeWithPadOrCropd,
    ToTensord, Resized, SpatialPadd
)

"""Legacy segmentation experiment using crop-or-pad preprocessing.
"""

#---------------general configuration-------------------
MAX_FILES = 25 #10_000 # pocet souboru pro testovani, pokud jich je vice, tak se pouzije jen prvnich MAX_FILES
config = {}
config["NAME"] = f"Atlas-heqv-{MAX_FILES}"
config["NUM_CLASSES"]=2
config["BINARY"]=True # pokud je True, tak se upravi labely na 0,1 (0 = pozadí, 1 = objekt) v datasetu
config["MAX_EPOCHS"]=600 # pak asi 600
config["LR"] = 1e-2
config["TRAIN_BATCH_SIZE"] = 128 #32
config["TEST_BATCH_SIZE"] =  128 #32
config["TRAIN"] = True
config["LOAD_TRAIN_MODEL"] = None # f"../Models/{config['NAME']}-final"
config["SAVE_EPOCH"] = 50
config["MIN_VAL_DICE"] = 0.65
config["SEED"]= 42 # seed pro replicabilitu
config["HEQV"] = True # pouziti Histogram Equalization
lrconfig = {}
lrconfig["LRReduceOnPlato"] = False
# plati jen pro LRReduceonPlato
lrconfig["LR_PATIENCE"] = 5
lrconfig["LR_RATIO"] = 0.8
# plati jen pro CosineAnnealingWarmRestarts
lrconfig["T0"]=5
lrconfig["T_MULT"]=2
lrconfig["ETA_MIN"]=1e-8


def get_train_transformation():
   """Build the legacy training pipeline with crop-or-pad preprocessing.

       Scale image intensities to [0, 1].
       Centrally crop or pad the image and label to 512 x 512 pixels.
       Apply random flips, rotations by multiples of 90 degrees, and zooms
       to both, plus Gaussian noise to the image. Finally, convert both
       entries to tensors.

       Returns:
           monai.transforms.Compose: Dictionary-based transform pipeline for
               "image" and "label", seeded with config["SEED"].


   """
   transforms = Compose([
       ScaleIntensityd(keys=["image"]),  # Normalizace obrazu [0,1]
       ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=(512, 512)),
       RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.5),  # Horizontální flip
       RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.5),  # Vertikální flip
       RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),  # Rotace o 90°
       RandZoomd(keys=["image", "label"], min_zoom=0.9, max_zoom=1.1, prob=0.3),
       RandGaussianNoised(keys=["image"], prob=0.2),
       ToTensord(keys=["image", "label"]),
   ])
   transforms.set_random_state(config["SEED"])
   return transforms

def get_train_transformation_with_heqv():
       """Build the legacy training pipeline with equalization and crop-or-pad preprocessing.

           Apply HistogramEqualizationd to the image, then scale its intensities
           to [0, 1].
           Centrally crop or pad the image and label to 512 x 512 pixels.
           Apply random flips, rotations by multiples of 90 degrees, and zooms
           to both, plus Gaussian noise to the image. Finally, convert both
           entries to tensors.

           Returns:
               monai.transforms.Compose: Dictionary-based transform pipeline for
                   "image" and "label", seeded with config["SEED"].

       """
       # Přidání  HistogramEqualization
       transforms = Compose([
           HistogramEqualizationd(keys=["image"]),  # Histogram Equalization
           ScaleIntensityd(keys=["image"]),  # Normalizace obrazu [0,1]
           ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=(512, 512)),
           RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.5),  # Horizontální flip
           RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.5),  # Vertikální flip
           RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),  # Rotace o 90°
           RandZoomd(keys=["image", "label"], min_zoom=0.9, max_zoom=1.1, prob=0.3),
           RandGaussianNoised(keys=["image"], prob=0.2),
           ToTensord(keys=["image", "label"]),
       ])
       transforms.set_random_state(config["SEED"])
       return transforms


def get_train_transformation_with_heqv_rp():
    """Build the training pipeline with equalization and resize-and-pad preprocessing.

       Apply HistogramEqualizationd to the image, then scale its intensities
       to [0, 1].
       Resize the image and label so their longest spatial dimension is
       512 pixels, preserving their aspect ratio, then pad both to
       512 x 512 pixels.
       Apply random flips, rotations by multiples of 90 degrees, and zooms
       to both, plus Gaussian noise to the image. Finally, convert both
       entries to tensors.

       Returns:
           monai.transforms.Compose: Dictionary-based transform pipeline for
               "image" and "label", seeded with config["SEED"].
    """
    # Přidání  HistogramEqualization
    transforms = Compose([
        HistogramEqualizationd(keys=["image"]),  # Histogram Equalization
        ScaleIntensityd(keys=["image"]),  # Normalizace obrazu [0,1]
        #ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=(512, 512)),
        Resized(keys=["image", "label"], spatial_size=512, size_mode="longest"),
        SpatialPadd(keys=["image", "label"], mode="constant", spatial_size=(512, 512)),
        RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.5),  # Horizontální flip
        RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.5),  # Vertikální flip
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),  # Rotace o 90°
        RandZoomd(keys=["image", "label"], min_zoom=0.9, max_zoom=1.1, prob=0.3),
        RandGaussianNoised(keys=["image"], prob=0.2),
        ToTensord(keys=["image", "label"]),
    ])
    transforms.set_random_state(config["SEED"])
    return transforms


def get_test_transformation():
    """Build the legacy evaluation pipeline with crop-or-pad preprocessing.

        Scale image intensities to [0, 1].
        Centrally crop or pad the image and label to 512 x 512 pixels.
        Convert both entries to tensors. No random augmentation is applied.

        Returns:
            monai.transforms.Compose: Dictionary-based transform pipeline for
                "image" and "label".
    """
    # Testovací transformace
    return Compose([
        ScaleIntensityd(keys=["image"]),
        ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=(512, 512)),
        ToTensord(keys=["image", "label"]),
    ])

def get_test_transformation_with_heqv():
    """Build the legacy evaluation pipeline with equalization and crop-or-pad preprocessing.

        Apply HistogramEqualizationd to the image, then scale its intensities
        to [0, 1].
        Centrally crop or pad the image and label to 512 x 512 pixels.
        Convert both entries to tensors. No random augmentation is applied.

        Returns:
            monai.transforms.Compose: Dictionary-based transform pipeline for
                "image" and "label".


    """
    # Testovací transformace s HistogramEqualization
    return Compose([
        HistogramEqualizationd(keys=["image"]),  # Histogram Equalization
        ScaleIntensityd(keys=["image"]),
        ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=(512, 512)),
        ToTensord(keys=["image", "label"]),
    ])

def get_test_transformation_with_heqv_rp():
    """Build the evaluation pipeline with equalization and resize-and-pad preprocessing.

        Apply HistogramEqualizationd to the image, then scale its intensities
        to [0, 1].
        Resize the image and label so their longest spatial dimension is
        512 pixels, preserving their aspect ratio, then pad both to
        512 x 512 pixels.
        Convert both entries to tensors. No random augmentation is applied.

        Returns:
            monai.transforms.Compose: Dictionary-based transform pipeline for
                "image" and "label".
    """
    return Compose([
        HistogramEqualizationd(keys=["image"]),  # Histogram Equalization
        ScaleIntensityd(keys=["image"]),
        Resized(keys=["image","label"],spatial_size=512, size_mode="longest"),
        SpatialPadd(keys=["image","label"],mode="constant", spatial_size=(512, 512)),
        ToTensord(keys=["image", "label"]),
    ])





if __name__=="__main__":
   # set seed pro replicabilitu
   set_seed(config["SEED"]) # nastaveni seed pro replicabilitu
   worker_init_fn = make_worker_seed_fn(config["SEED"])
   seeded_generator = get_generator(config["SEED"])
   #==========================
   print("Atlas segmentation model")
   data_path = "../data_Atlas-vertebra" #"../../../Data-gauss-kaskada/Pets/Pets_converted"
   folds_path = f"../Data-gauss-kaskada/Atlas_vertebra_folds"
   images_path = os.path.join(data_path, "datasets-PNG")
   labels_path = os.path.join(data_path, "datasets-NPY")
   folds= get_split_files(images_path=images_path,
                          labels_path=labels_path,
                          folds_path=folds_path,
                          dataset_name="atlas_vertebra", max_files=MAX_FILES)
   for fold_id, fold in enumerate(folds):
      print(f"Fold {fold_id}")
      print(f"Train images: {len(fold['train']['image_name'])}")
      print(f"Train labels: {len(fold['train']['label_name'])}")
      print(f"Val images: {len(fold['val']['image_name'])}")
      print(f"Val labels: {len(fold['val']['label_name'])}")
      if config["HEQV"]:
          print("Using Histogram Equalization")
          train_transformation = get_train_transformation_with_heqv()
          val_transformation = get_test_transformation_with_heqv()
      else:
          print("Not using Histogram Equalization")
          train_transformation = get_train_transformation()
          val_transformation = get_test_transformation()

      train_dataset=AtlasDataset(images=fold['train']['image_path'],
                                masks=fold['train']['label_path'],
                                classes=config["NUM_CLASSES"],
                                image_transform=train_transformation,
                                 binary=config["BINARY"],)
      train_loader = DataLoader(train_dataset,
                                batch_size=config["TRAIN_BATCH_SIZE"],
                                shuffle=True,
                                num_workers=16,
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
                                 num_workers=16,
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
      loss_function = DiceLoss(include_background=False, to_onehot_y=False, softmax=True)
      optimizer = torch.optim.Adam(model.parameters(), config["LR"])
      if config["TRAIN"]:
          epoch = 0 # default initil epoch
          if config["LOAD_TRAIN_MODEL"] is not None:  # Pokud je zadáno jméno modelu, tak se načte
              # load stored model for next training
              model, optimizer, epoch = load_model(model, optimizer,
                                                   filepath=f"./Models/{config['LOAD_TRAIN_MODEL']}-fold-{fold_id}.pth",
                                                   device=device)
          # run training loop for fold
          training_loop(model=model, loss_function=loss_function,
                        optimizer=optimizer, train_loader=train_loader,
                        val_loader=test_loader,
                        config=config, lrconfig=lrconfig,
                        fold_id=fold_id, start_epoch=epoch,)

          save_model(model, optimizer, epoch=config["MAX_EPOCHS"],
                     filepath=f"./Models/{config['NAME']}-fold-{fold_id}-final.pth")



