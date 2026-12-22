"""App-wide settings: folder paths, window title and size."""

from pathlib import Path

# Project folders
ROOT_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT_DIR / "images"   # put input CT images here
OUTPUT_DIR = ROOT_DIR / "output"   # saved results (for the report) go here
SAMPLE_IMAGE = IMAGES_DIR / "lung_cancer.png"  # offered as "Use sample image"

# Window
APP_TITLE = "LungScan — Lung Cancer Detection (DIP Assignment 01)"

# Scale reference: total lung area (pixels) of the sample image. The assignment's
# 40 x 30 structuring element and the SVM's training shapes are sized for this;
# other images are scaled by their own lung area, so any resolution works.
REFERENCE_LUNG_AREA = 21103

# Images larger than this (longest side, pixels) are shrunk on loading, so the
# app stays fast with big photos or screenshots. CT slices are usually 512 x 512.
MAX_IMAGE_SIDE = 1600
