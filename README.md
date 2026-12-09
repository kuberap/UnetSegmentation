# Image Segmentation Experiments

Source code accompanying the article, covering 2D segmentation experiments
on Atlas vertebra images, lung images, and pet images.

The experiments use PyTorch and MONAI, with a 2D U-Net, Dice loss, and
evaluation based on Dice and intersection over union (IoU).

## Experiment versions

The resize-and-pad preprocessing variant, identified by `rp` in experiment
filenames, was used for the computations reported in the article. It
resizes images and masks while preserving their aspect ratio, then pads
them to 512 × 512 pixels.

The corresponding experiment variants without `rp` use the older
crop-or-pad preprocessing. They remain in the repository for historical
reference and were not used for the computations reported in the article.

This naming distinction applies to experiment variants. Shared dataset
classes, training routines, evaluation routines, and utilities are also
used by the `rp` experiments.



## Source layout

| Directory | Contents |
| --- | --- |
| `Src/Atlas/` | Atlas datasets, binary and multiclass experiments, and visualization scripts |
| `Src/Lungs/` | Lung dataset and experiment scripts |
| `Src/Pets/` | Pet dataset and experiment scripts |
| `Src/Models/` | Shared training, checkpoint, and evaluation routines |
| `Src/Utils/` | Fold loading, preprocessing, metrics, and random seed helpers |

Atlas scripts containing `reduced` restrict training to the first
`TRAIN_REDUCTION` samples of each selected training fold. Validation
samples are not restricted by this setting.

## Dependencies

Main dependencies are Python, PyTorch, MONAI, NumPy, pandas, Pillow,
OpenCV, and TensorBoard.

The supplied source archive does not specify dependency versions.

## Data

Experiments expect prepared images, NumPy segmentation masks, and CSV
files defining the training and validation folds. These inputs are not
included in the source archive.

Fold CSV files must contain `image` and `label` columns and follow
these naming patterns:

- `train_<dataset_name>_fold_<i>.csv`
- `val_<dataset_name>_fold_<i>.csv`

Images are loaded as RGB. Two-dimensional class-index masks are converted
to one-hot arrays by the dataset classes.

Atlas supports binary segmentation with two classes and multiclass
segmentation with seven classes, including background.

## Running experiments

Configure the paths and experiment settings inside the selected script
before running it. Relative paths are resolved from the current working
directory.

Review `MAX_FILES`, `START_FOLD`, and `TRAIN_REDUCTION` where present,
together with the training configuration and checkpoint paths. Create
any required output directories.

Example training commands, run from the repository root:

    python Src/Atlas/atlas_model_rp.py
    python Src/Atlas/atlas_model_multiclass_rp.py
    python Src/Lungs/lungs_model_rp.py
    python Src/Pets/pets_model_rp.py

Evaluation scripts load trained checkpoints and export metric tables.
Use batch size 1 for the per-image evaluation routines. Visualization
variants also support image outputs.

## Outputs

Training writes checkpoints and TensorBoard logs. Evaluation writes
CSV metric tables and, where enabled, segmentation visualizations.
Output locations are configured in the scripts.

Datasets and trained checkpoints are not included in the supplied
source archive.
