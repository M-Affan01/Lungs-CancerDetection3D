"""Step 1 - Input gray level image.

MATLAB:
    I = imread('lung_cancer.png');
    figure, imshow(I)
"""

from pathlib import Path

from src.config import MAX_IMAGE_SIDE
from src.utils.image_io import (read_image, shrink_to_fit, to_grayscale, to_uint8,
                                trim_light_margin)
from src.utils.plotting import show_gray

SUMMARY = "Read the lung CT scan and show it as a grayscale image."

EXPLANATION = (
    "A <b>CT scan</b> is a cross-section X-ray picture of the chest. "
    "It is read as a <b>grayscale</b> image: every pixel is one number from "
    "<b>0 (black)</b> to <b>255 (white)</b>.<br><br>"
    "Dark areas are the air-filled <b>lungs</b>; bright areas are "
    "<b>tissue and bone</b>. A tumour shows up as a bright spot inside the dark lung."
    "<br><br>Any PNG, JPG, BMP, TIFF or DICOM (.dcm) file works. Colour pictures are "
    "converted to gray, 16-bit scans to 8-bit, a plain light margin (like the frame "
    "of a MATLAB figure screenshot) is cut off, and very large pictures are scaled "
    "down to keep the app fast."
)

MATLAB_CODE = """I = imread('lung_cancer.png');
figure, imshow(I)"""

REQUIRES = []        # nothing needed before this step
PRODUCES = ["I"]     # the grayscale image


def load(image_path):
    """Load the CT image from disk as an 8-bit grayscale image (I)."""
    original = read_image(image_path)
    channels = 1 if original.ndim == 2 else original.shape[2]
    gray = to_uint8(to_grayscale(original))
    trimmed, margin = trim_light_margin(gray)
    image = shrink_to_fit(trimmed, MAX_IMAGE_SIDE)
    return {
        "I": image,
        "trimmed": margin,
        "file_name": Path(image_path).name,
        "original_format": f"{channels} ch · {original.dtype}",
        "original_size": gray.shape,
    }


def plot(figure, results):
    show_gray(figure.add_subplot(111), results["I"], f"Input image ({results['file_name']})")


def stats(results):
    image = results["I"]
    height, width = image.shape
    return [
        ("File", results["file_name"], "Name of the loaded image file."),
        ("Width", f"{width} px", "Number of pixel columns."),
        ("Height", f"{height} px", "Number of pixel rows."),
        ("Total pixels", f"{image.size:,}", "Width × height."),
        ("Stored as", results["original_format"],
         "Channels and bit depth of the file on disk, before converting to 8-bit gray."
         + _resize_note(results)),
        ("Min", int(image.min()), "Darkest gray level (0 = black)."),
        ("Max", int(image.max()), "Brightest gray level (255 = white)."),
        ("Mean", f"{image.mean():.2f}", "Average gray level of all pixels."),
    ]


def _resize_note(results):
    notes = []
    if any(results.get("trimmed", ())):
        top, bottom, left, right = results["trimmed"]
        notes.append(f" A plain light margin was cut off (top {top}, bottom {bottom}, "
                     f"left {left}, right {right} px), e.g. the frame of a screenshot.")
    original = results.get("original_size")
    if original is not None and max(original) > max(results["I"].shape) + 1:
        notes.append(f" The picture was {original[1]} × {original[0]} px and was scaled "
                     "down to keep the app fast.")
    return "".join(notes)
