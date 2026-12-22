"""Cut a labelled test set of CT pictures out of real chest CT scans.

    py -m src.evaluation.build_dataset            # 25 lung-cancer patients
    py -m src.evaluation.build_dataset --cases 40

Source: Medical Segmentation Decathlon, Task 06 Lung (public, on Kaggle as
shreydan/msd-lung-tumours): chest CT scans of lung-cancer patients, with the
tumour drawn by experts on every slice.

From each patient:
    TUMOUR pictures   up to 6 slices that cut through the tumour
                      (cross-section of at least MIN_TUMOUR_MM2), spread over its height
    NORMAL pictures   up to 6 slices through the lungs at least NEG_GAP_MM away from
                      any slice of the tumour (so they contain no marked tumour)

Each slice becomes a picture like the sample of step 1: lung window
(-1350 .. +150 HU), cropped to the body, 8-bit PNG. Its tumour outline is saved
next to it (..._mask.png). The list with the truth is labels.csv.

Scans are downloaded one at a time and deleted after cutting, so only the
small pictures stay on disk (~25 MB).
"""

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from src import config
from src.ct3d.volume_io import load_volume

DATASET = "shreydan/msd-lung-tumours"
# training cases of Task 06 (the ones with expert tumour outlines)
MSD_CASES = ["001", "003", "004", "005", "006", "009", "010", "014", "015", "016", "018",
             "020", "022", "023", "025", "026", "027", "028", "029", "031", "033", "034",
             "036", "037", "038", "041", "042", "043", "044", "045", "046", "047", "048",
             "049", "051", "053", "054", "055", "057", "058", "059", "061", "062", "064",
             "065", "066", "069", "070", "071", "073", "074", "075", "078", "079", "080",
             "081", "083", "084", "086", "092", "093", "095", "096"]

OUT = config.ROOT_DIR / "datasets" / "eval_slices"
LOCAL = config.ROOT_DIR / "datasets" / "lung_tumour_msd"
WINDOW = (-1350, 150)          # lung window, like the sample picture
POS_PER_CASE = 6
NEG_PER_CASE = 6
MIN_TUMOUR_MM2 = 50            # about 8 mm across: smaller tips of a tumour are skipped
NEG_GAP_MM = 30
FIELDS = ["file", "case", "z", "label", "tumour_mm2", "tumour_px", "pixel_mm",
          "width", "height"]


def to_picture(hu):
    low, high = WINDOW
    return np.clip((hu.astype(np.float32) - low) / (high - low) * 255, 0, 255).astype(np.uint8)


def body_box(hu):
    """Bounding box (r0, r1, c0, c1) of the patient's body in one slice."""
    body = hu > -500
    labels, count = ndimage.label(body)
    if count == 0:
        return 0, hu.shape[0], 0, hu.shape[1]
    sizes = ndimage.sum(body, labels, range(1, count + 1))
    body = ndimage.binary_fill_holes(labels == 1 + int(np.argmax(sizes)))
    rows, cols = np.nonzero(body.any(axis=1))[0], np.nonzero(body.any(axis=0))[0]
    m = 4
    return (max(0, rows[0] - m), min(hu.shape[0], rows[-1] + m + 1),
            max(0, cols[0] - m), min(hu.shape[1], cols[-1] + m + 1))


def lung_area(hu):
    """Air inside the body (pixels), per slice: how much lung a slice shows."""
    areas = np.zeros(hu.shape[0])
    for z in range(hu.shape[0]):
        body = ndimage.binary_fill_holes(hu[z] > -500)
        areas[z] = np.count_nonzero(body & (hu[z] < -400))
    return areas


def spread(indices, count):
    """Up to count indices, evenly spread."""
    indices = np.asarray(indices)
    if len(indices) <= count:
        return list(indices)
    return list(indices[np.linspace(0, len(indices) - 1, count).round().astype(int)])


def cut_case(case, image_path, mask_path):
    volume = load_volume(image_path)
    mask = load_volume(mask_path).hu > 0
    if mask.shape != volume.hu.shape:
        raise ValueError(f"mask {mask.shape} does not match scan {volume.hu.shape}")
    sz, sy, sx = volume.spacing
    tumour_mm2 = mask.sum(axis=(1, 2)) * sy * sx
    lungs = lung_area(volume.hu)
    good = lungs >= 0.3 * lungs.max()
    tumour_z = np.nonzero(tumour_mm2 > 0)[0]
    positives = spread(np.nonzero(good & (tumour_mm2 >= MIN_TUMOUR_MM2))[0], POS_PER_CASE)
    if tumour_z.size:
        gap = np.array([np.abs(tumour_z - z).min() * sz for z in range(len(lungs))])
    else:
        gap = np.full(len(lungs), np.inf)
    negatives = spread(np.nonzero(good & (gap >= NEG_GAP_MM))[0], NEG_PER_CASE)

    rows = []
    for z, label in [(z, 1) for z in positives] + [(z, 0) for z in negatives]:
        r0, r1, c0, c1 = body_box(volume.hu[z])
        picture = to_picture(volume.hu[z, r0:r1, c0:c1])
        name = f"lung_{case}_{z:03d}"
        cv2.imwrite(str(OUT / f"{name}.png"), picture)
        if label:
            cv2.imwrite(str(OUT / f"{name}_mask.png"),
                        mask[z, r0:r1, c0:c1].astype(np.uint8) * 255)
        rows.append({"file": f"{name}.png", "case": case, "z": int(z), "label": label,
                     "tumour_mm2": round(float(tumour_mm2[z]), 1),
                     "tumour_px": int(mask[z, r0:r1, c0:c1].sum()),
                     "pixel_mm": round(float(sx), 4),
                     "width": c1 - c0, "height": r1 - r0})
    return rows


def _fetch(path):
    import kagglehub
    return Path(kagglehub.dataset_download(DATASET, path=path))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", type=int, default=25, help="number of patients")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    table = OUT / "labels.csv"
    done = {}
    if table.exists():
        with open(table, newline="") as f:
            for row in csv.DictReader(f):
                done.setdefault(row["case"], []).append(row)

    # cases already on disk first, then downloads
    local = [c for c in MSD_CASES if (LOCAL / f"IMG_lung_{c}.nii.gz").exists()]
    order = local + [c for c in MSD_CASES if c not in local]
    all_rows = [row for rows in done.values() for row in rows]
    for case in order:
        if len(done) >= args.cases:
            break
        if case in done:
            continue
        downloaded = []
        try:
            if case in local:
                image = LOCAL / f"IMG_lung_{case}.nii.gz"
                mask = LOCAL / f"TUMOUR_lung_{case}.nii.gz"
            else:
                mask = _fetch(f"Task06_Lung/labelsTr/lung_{case}.nii")
                downloaded.append(mask)
                image = _fetch(f"Task06_Lung/imagesTr/lung_{case}.nii")
                downloaded.append(image)
            rows = cut_case(case, image, mask)
        except Exception as error:          # a missing case or a broken file: skip it
            print(f"skip lung_{case}: {error}")
            continue
        finally:
            for path in downloaded:          # keep the disk small
                try:
                    os.remove(path)
                except OSError:
                    pass
        done[case] = rows
        all_rows += rows
        with open(table, "w", newline="") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(all_rows)
        positives = sum(int(r["label"]) for r in rows)
        print(f"lung_{case}: {positives} tumour + {len(rows) - positives} normal pictures "
              f"({len(done)}/{args.cases})", flush=True)
    print("labels:", table.relative_to(config.ROOT_DIR))


if __name__ == "__main__":
    main()
