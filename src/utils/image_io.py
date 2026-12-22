"""Helpers to read, convert and save images.

np.fromfile + cv2.imdecode is used instead of cv2.imread, because
cv2.imread fails on Windows paths that contain spaces or non-English letters.
"""

import cv2
import numpy as np


# File types the app accepts
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".dcm")

# Lung window for CT scans in Hounsfield units (centre -600, width 1500):
# air (-1000) is black, soft tissue and bone are white.
LUNG_WINDOW = (-1350, 150)


def read_image(path):
    """Read any image file from disk exactly as stored (colour, alpha, 16-bit).

    DICOM (.dcm, the format CT scanners save) is converted to Hounsfield units
    and shown with the lung window.
    """
    if str(path).lower().endswith(".dcm"):
        return read_dicom(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image:\n{path}")
    return image


def read_dicom(path):
    """One DICOM slice as an 8-bit image (lung window when the file is a CT scan)."""
    try:
        import pydicom
    except ImportError as error:
        raise ValueError("Opening DICOM files needs the pydicom package:\n"
                         "py -m pip install pydicom") from error
    dataset = pydicom.dcmread(str(path))
    pixels = dataset.pixel_array.astype(np.float64)
    if pixels.ndim == 3 and pixels.shape[-1] not in (3, 4):
        pixels = pixels[pixels.shape[0] // 2]        # a volume: take the middle slice
    slope = float(getattr(dataset, "RescaleSlope", 1))
    intercept = float(getattr(dataset, "RescaleIntercept", 0))
    if getattr(dataset, "Modality", "") == "CT":
        low, high = LUNG_WINDOW
        hounsfield = pixels * slope + intercept
        return np.round((np.clip(hounsfield, low, high) - low) / (high - low) * 255).astype(np.uint8)
    return to_uint8(pixels)


def shrink_to_fit(image, max_side):
    """Scale an image down (keeping its shape) so its longest side is at most max_side."""
    longest = max(image.shape[:2])
    if longest <= max_side:
        return image
    scale = max_side / longest
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def trim_light_margin(image, min_level=200, tolerance=10, share=0.8):
    """Cut away a light, plain margin around the picture (e.g. the gray frame and
    title of a MATLAB figure screenshot, or white paper around a scan).

    Only a LIGHT margin is removed: a CT scan's own black background stays.
    A row/column at the edge is margin if at least `share` of its pixels are
    within `tolerance` of the margin colour (so a title text line still counts).
    Returns (trimmed image, (top, bottom, left, right) pixels removed).
    """
    ring = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]]).astype(int)
    colour = int(np.median(ring))
    if colour < min_level or np.mean(np.abs(ring - colour) <= tolerance) < 0.9:
        return image, (0, 0, 0, 0)
    plain = np.abs(image.astype(int) - colour) <= tolerance
    rows, cols = plain.mean(axis=1) >= share, plain.mean(axis=0) >= share

    def run_length(flags):
        return int(np.argmin(flags)) if not flags.all() else len(flags)

    top, bottom = run_length(rows), run_length(rows[::-1])
    left, right = run_length(cols), run_length(cols[::-1])
    if top + bottom >= image.shape[0] - 16 or left + right >= image.shape[1] - 16:
        return image, (0, 0, 0, 0)            # nothing (or almost nothing) would be left
    return (image[top:image.shape[0] - bottom, left:image.shape[1] - right],
            (top, bottom, left, right))


def to_grayscale(image):
    """Convert a colour image to grayscale (same weights as MATLAB rgb2gray)."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_uint8(image):
    """Scale any bit depth (e.g. 16-bit CT scans) to 8-bit 0-255."""
    if image.dtype == np.uint8:
        return image
    image = image.astype(np.float64)
    low, high = image.min(), image.max()
    if high == low:
        return np.zeros(image.shape, np.uint8)
    return np.round((image - low) / (high - low) * 255).astype(np.uint8)


def save_image(path, image):
    """Save an image to disk (works with any Windows path)."""
    extension = str(path).rsplit(".", 1)[-1]
    ok, buffer = cv2.imencode("." + extension, image)
    if not ok:
        raise ValueError(f"Could not save image:\n{path}")
    buffer.tofile(str(path))
