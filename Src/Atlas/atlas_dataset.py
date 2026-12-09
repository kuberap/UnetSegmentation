import os

from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class AtlasDataset(Dataset):
    """Initialize the Atlas dataset and cache images and masks in memory.

            Images are loaded as RGB arrays with shape (3, H, W). Two-dimensional
            class-index masks are converted to one-hot arrays with shape
            (classes, H, W). Other mask shapes are cached without one-hot conversion.

            Args:
                images (Sequence[str]): Image paths ordered to match the mask paths.
                masks (Sequence[str]): Paths to NumPy segmentation masks.
                image_transform (Callable, optional): Transform applied when retrieving
                    a sample. It must accept and return a dictionary containing the
                    keys "image" and "label".
                classes (int): Number of segmentation classes, including background.
                binary (bool): Whether to clip mask values to [0, classes - 1].
                    With classes=2, positive class indices are merged into a single
                    foreground class.

            Notes:
                Image and mask sequences must have matching lengths and order.
                Class-index masks must contain integer indices valid for the specified
                number of classes after optional clipping.
    """
    def __init__(self, images,masks, image_transform=None, classes=2, binary=True):
        """
        Dataset pro načítání obrázků a masek z Atlas datasetu.
        Args:

        """
        self.image_transform = image_transform
        self.image_filenames = images
        self.label_filenames = masks
        #print("Create cache")
        self.image_cache = []
        self.label_cache = []
        for idx in range(len(self.label_filenames)):
            img_path = self.image_filenames[idx]
            image = Image.open(img_path).convert("RGB")  # Konverze na 3 kanály
            image = np.transpose(image, (2, 0, 1))
            self.image_cache.append(image)

            # Načtení masky (NPY)
            label_path = self.label_filenames[idx]
            label = np.load(label_path)  # Načtení Numpy pole
            if binary: # Pokud je binární, tak všechny labely 1,2,.. převede na
                # 0,1 (0 = pozadí, 1 = objekt) musí být počet tříd nastaven na 2
                label = np.clip(label, 0, classes - 1) # Oříznutí hodnot na rozsah [0, classes-1]
            #print(f"max label value: {np.max(label)}")
            if len(label.shape) == 2:
               label = np.eye(classes)[label].transpose(2,0,1)

            self.label_cache.append(label)

    def __len__(self):
        """Return the number of images in the dataset."""
        return len(self.image_filenames)

    def __getitem__(self, idx):
        """Retrieve a cached image-mask pair and apply the optional transform.

                Args:
                    idx (int): Index of the sample to retrieve.

                Returns:
                    tuple: Image and segmentation mask. Without a transform, these are
                        cached NumPy arrays. With a transform, their types and spatial
                        dimensions depend on the transform.
        """
        # Načtení obrázku (PNG)
        label = self.label_cache[idx]
        # print(label.flags.writeable)
        # label = label.copy() # <<<
        # print(f"Label shape: {label.shape}")
        # print(label.flags.writeable)
        # print("--------------")

        image = self.image_cache[idx]
        data = {"image": image, "label": label}
        if self.image_transform: #
            data = self.image_transform(data)

        return data["image"], data["label"]