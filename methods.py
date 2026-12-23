"""Classical enhancement methods. Images use OpenCV BGR uint8 format."""
import cv2
import numpy as np


def gamma_correction(image, gamma=0.5):
    """Apply out = 255 * (in/255)**gamma; gamma < 1 brightens."""
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('gamma must be finite and positive')
    table = np.rint(255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return cv2.LUT(image, table)


def histogram_equalization(image):
    """Equalize luminance globally, preserving chroma channels."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def clahe(image, clip_limit=2.0, tile_size=8):
    """Contrast-limited adaptive equalization of luminance."""
    if clip_limit <= 0 or tile_size < 1:
        raise ValueError('clip_limit and tile_size must be positive')
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    operator = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    ycrcb[:, :, 0] = operator.apply(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
