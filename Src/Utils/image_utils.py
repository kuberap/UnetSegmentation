import numpy as np
import cv2
from monai.transforms import MapTransform

class HistogramEqualizationd(MapTransform):
    def __init__(self, keys):
        """Initialize histogram equalization for selected dictionary entries.

         Args: keys (str or Sequence[str]): Dictionary keys whose image arrays
               will be processed.
        """
        super().__init__(keys)

    def __call__(self, data):
        """Equalize selected images and return a shallow copy of the input mapping.

               Two-dimensional images use global histogram equalization. Channel-first
               images use CLAHE independently on each channel, with clipLimit=2.0
               and tileGridSize=(8, 8). Input arrays are cast to uint8 before processing.

               Args:
                   data (Mapping): Input entries containing two-dimensional images or
                       channel-first images with shape (C, H, W) under the selected keys.

               Returns:
                   dict: Shallow copy with selected images replaced by equalized uint8
                       arrays. Other entries are retained.
        """
        d = dict(data)
        for key in self.keys:
            img = d[key]
            # Předpoklad: img je 2D numpy array (např. [H, W])
            if img.ndim == 2:
                d[key] = cv2.equalizeHist(img.astype(np.uint8))
            else:
                # Použít adaptivní CLAHE na každém kanálu zvlášť
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                d[key] = np.stack([clahe.apply(img[i].astype(np.uint8)) for i in range(img.shape[0])])
        return d
