import numpy as np
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from monai.losses import DiceLoss
from monai.networks.nets import UNet
from Src.Models.training import load_model
from Src.Models.testing_visu import testing_loop_visu
from Src.Utils.data_utils import get_split_files
from Src.Utils.replicability import set_seed, make_worker_seed_fn, get_generator
from Src.Lungs.lungs_dataset import LungsDataset
from Src.Lungs.lungs_model_rp import get_test_transformation_rp, get_test_transformation_with_heqv_rp

import torch
from torch.utils.data import  DataLoader


"""Segmentation experiment using resize-and-pad (rp) preprocessing.
"""
#---------------general configuration-------------------
MAX_FILES = 1000 # pocet souboru pro testovani
config = {}
config["NAME"] = f"Lungs-heqv-rp-{MAX_FILES}" # jmeno modelu heqv nebo bez
config["NUM_CLASSES"]=2
config["MAX_EPOCHS"]=600 # pak asi 600
config["LR"] = 1e-2
config["TRAIN_BATCH_SIZE"] = 1 #32 #pro vypis vysledku za kazdy soubor
config["TEST_BATCH_SIZE"] =  1 #32
config["TRAIN"] = False
config["LOAD_TRAIN_MODEL"] = f"./Models-rp/{config['NAME']}" # from root
config["SAVE_EPOCH"] = 50
config["MIN_VAL_DICE"] = 0.65
config["SEED"]= 42 # seed pro replicabilitu
config["HEQV"] = True # pouziti Histogram Equalization



if __name__=="__main__":
   # set seed pro replicabilitu
   set_seed(config["SEED"]) # nastaveni seed pro replicabilitu
   worker_init_fn = make_worker_seed_fn(config["SEED"])
   seeded_generator = get_generator(config["SEED"])
   #==========================
   print("Lungs segmentation model RP preprocesing version")
   data_path = "../Data-gauss-kaskada/Lungs/MontgomerySetConverted" # from root
   images_output_path = "../Visualisation_cascade/Lungs"
   os.makedirs(images_output_path, exist_ok=True) # create directory for image output

   folds_path = f"{data_path}/Folds"
   images_path = os.path.join(data_path, "CXR_png")
   labels_path = os.path.join(data_path, "MaskNPY")
   folds= get_split_files(images_path=images_path,
                          labels_path=labels_path,
                          folds_path=folds_path,
                          dataset_name="montgomery_lungs", max_files=MAX_FILES)
   for fold_id, fold in enumerate(folds):
      print(f"Fold {fold_id}")
      images_output_fold_path = f"{images_output_path}/fold_{fold_id}"
      os.makedirs(images_output_fold_path, exist_ok=True)  # create fold dir if not exists

      images_output_fold_path_val= f"{images_output_fold_path}/val"
      os.makedirs(images_output_fold_path_val, exist_ok=True)

      images_output_fold_path_train= f"{images_output_fold_path}/train"
      os.makedirs(images_output_fold_path_train, exist_ok=True)

  #   print(f"Train images: {len(fold['train']['image_name'])}")
  #    print(f"Train labels: {len(fold['train']['label_name'])}")
  #    print(f"Val images: {len(fold['val']['image_name'])}")
  #    print(f"Val labels: {len(fold['val']['label_name'])}")
      if config["HEQV"]:
         train_transformation = get_test_transformation_with_heqv_rp()
         val_transformation = get_test_transformation_with_heqv_rp()
      else:
         train_transformation = get_test_transformation_rp()
         val_transformation = get_test_transformation_rp()
      train_dataset=LungsDataset(images=fold['train']['image_path'],
                                masks=fold['train']['label_path'],
                                classes=config["NUM_CLASSES"],
                                image_transform=train_transformation,)
      train_loader = DataLoader(train_dataset,
                                batch_size=config["TRAIN_BATCH_SIZE"],
                                shuffle=False,
                                num_workers=1,
                                pin_memory=torch.cuda.is_available(),
                                worker_init_fn=worker_init_fn,
                                generator=seeded_generator
                                )

      test_dataset=LungsDataset(images=fold['val']['image_path'],
                               masks=fold['val']['label_path'],
                               classes=config["NUM_CLASSES"],
                               image_transform=val_transformation,)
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
          spatial_dims=2,  # spatial dim
          in_channels=3,  # in channels (RGB = 3)
          out_channels=config["NUM_CLASSES"],  #num classes
          channels=(16, 32, 64, 128, 256),  # channels in network layer
          strides=(2, 2, 2, 2),  # stride
          num_res_units=2  # residuals
      ).to(device)
      optimizer = torch.optim.Adam(model.parameters(), config["LR"])
      if config["LOAD_TRAIN_MODEL"] is not None:  # Pokud je zadáno jméno modelu, tak se načte
       # load stored model for testing
         model, optimizer, epoch = load_model(model, optimizer=optimizer,
                                                   filepath=f"{config['LOAD_TRAIN_MODEL']}-fold-{fold_id}-final.pth",
                                                   device=device)
         result_df_fold_val = testing_loop_visu(model, test_loader, files = fold['val']['image_name'], image_output_path=images_output_fold_path_val )
         result_df_fold_train =testing_loop_visu(model, train_loader, files = fold['train']['image_name'], image_output_path=images_output_fold_path_train )
         result_df_fold_val.to_csv(f"./Results-rp/Lungs/{config['NAME']}-fold-{fold_id}-val.csv", index=False)
         result_df_fold_train.to_csv(f"./Results-rp/Lungs/{config['NAME']}-fold-{fold_id}-train.csv", index=False)
         print(f"---------- fold {fold_id} --------")
         print("VALIDATION RESULTS")
         print(result_df_fold_val.describe().loc["mean"])
         print("TRAINING RESULTS")
         print(result_df_fold_train.describe().loc["mean"])





