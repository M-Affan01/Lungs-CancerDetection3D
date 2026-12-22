"""Read a CT volume (a stack of slices) in Hounsfield units (HU).

Supported:
    .nii / .nii.gz   NIfTI file (e.g. the Kaggle "Finding lungs in CT data" set)
    folder of .dcm   one DICOM file per slice (the format of hospital scanners)

Every volume comes back as a Volume with
    hu        int16 array, shape (slices, rows, columns) = (z, y, x)
    spacing   voxel size in millimetres, (z, y, x)
Slices are ordered head (z = 0) to feet, rows front (y = 0) to back, and the
patient's right on the left of the image (the usual radiology display).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

VOLUME_SUFFIXES = (".nii", ".nii.gz")


@dataclass
class Volume:
    hu: np.ndarray
    spacing: tuple
    name: str
    source: str

    @property
    def shape(self):
        return self.hu.shape

    @property
    def size_mm(self):
        return tuple(n * s for n, s in zip(self.hu.shape, self.spacing))


def is_volume_path(path):
    path = Path(path)
    if path.is_dir():
        return any(path.glob("*.dcm"))
    return path.name.lower().endswith(VOLUME_SUFFIXES)


def load_volume(path):
    path = Path(path)
    if path.is_dir():
        return _read_dicom_folder(path)
    if path.name.lower().endswith(VOLUME_SUFFIXES):
        return _read_nifti(path)
    raise ValueError(f"Not a CT volume: {path.name}. Open a .nii/.nii.gz file "
                     "or a folder of DICOM (.dcm) slices.")


def _read_nifti(path):
    import nibabel as nib

    image = nib.load(str(path))
    shape = image.shape[:3]
    if len(image.shape) < 3:
        raise ValueError(f"{path.name} is not a 3D volume (shape {image.shape}).")

    # Files store slices along the first or the last axis; the slice axis is the
    # one with the odd size (CT slices are square, e.g. 512 x 512).
    slices_last = shape[1] != shape[2] and shape[0] == shape[1]
    if slices_last:
        # Standard NIfTI: (x, y, z) in RAS+ world axes. Turn it into the radiology
        # display: z head -> feet, y front -> back, x patient right -> left.
        image = nib.as_closest_canonical(image)
    data = np.asarray(image.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    zooms = tuple(float(z) for z in image.header.get_zooms()[:3])
    hu = data if data.dtype == np.int16 else np.clip(np.rint(data), -2048, 4095).astype(np.int16)
    if slices_last:
        hu = np.transpose(hu, (2, 1, 0))[::-1, ::-1, ::-1]   # (x,y,z) -> (z,y,x), flipped
        zooms = (zooms[2], zooms[1], zooms[0])
    name = path.name.split(".")[0]
    return Volume(np.ascontiguousarray(hu), zooms, name, str(path))


def _read_dicom_folder(folder):
    import pydicom

    slices = []
    for file in sorted(folder.glob("*.dcm")):
        ds = pydicom.dcmread(str(file))
        if "PixelData" not in ds:
            continue
        position = float(ds.ImagePositionPatient[2]) if "ImagePositionPatient" in ds \
            else float(getattr(ds, "InstanceNumber", len(slices)))
        slices.append((position, ds))
    if len(slices) < 3:
        raise ValueError(f"{folder.name} has fewer than 3 DICOM slices: not a 3D scan.")

    slices.sort(key=lambda item: -item[0])        # head first (largest z first)
    first = slices[0][1]
    rows, cols = first.pixel_array.shape
    hu = np.empty((len(slices), rows, cols), np.int16)
    for i, (_, ds) in enumerate(slices):
        pixels = ds.pixel_array.astype(np.float32)
        pixels = pixels * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
        hu[i] = np.clip(pixels, -2048, 4095)

    positions = [p for p, _ in slices]
    dz = float(np.median(np.abs(np.diff(positions)))) or float(getattr(first, "SliceThickness", 1))
    dy, dx = (float(v) for v in getattr(first, "PixelSpacing", (1, 1)))
    return Volume(hu, (dz, dy, dx), folder.name, str(folder))
