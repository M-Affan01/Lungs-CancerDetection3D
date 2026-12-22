"""Download the example CT scans used by the 3D CT Studio (public Kaggle data).

Run from the project folder:   py -m src.ct3d.download

    datasets/lung_ct_3d/        kmader/finding-lungs-in-ct-data
        IMG_xxxx.nii.gz         4 whole chest CT scans
        MASK_xxxx.nii.gz        lung outlines drawn by experts (used for the "Match" score)
    datasets/lung_tumour_msd/   shreydan/msd-lung-tumours (Medical Segmentation Decathlon,
                                Task 06: lung cancer patients)
        IMG_lung_xxx.nii.gz     3 chest CT scans of patients with lung cancer
        TUMOUR_lung_xxx.nii.gz  the tumour drawn by experts (shown in violet in 3D)

No Kaggle account is needed for these public files. About 900 MB in total.
"""

import gzip
import shutil

from src import config

DATASETS = config.ROOT_DIR / "datasets"

FINDING_LUNGS = ("kmader/finding-lungs-in-ct-data", ["0002", "0031", "0059", "0078"])
MSD_TUMOURS = ("shreydan/msd-lung-tumours", ["057", "078", "038"])


def _fetch(dataset, path):
    import kagglehub
    return kagglehub.dataset_download(dataset, path=path)


def main():
    folder = DATASETS / "lung_ct_3d"
    folder.mkdir(parents=True, exist_ok=True)
    dataset, ids = FINDING_LUNGS
    for case in ids:
        for kind in ("MASK", "IMG"):
            target = folder / f"{kind}_{case}.nii.gz"
            if not target.exists():
                shutil.copy(_fetch(dataset, f"3d_images/{kind}_{case}.nii.gz"), target)
            print("ok", target.relative_to(config.ROOT_DIR))

    folder = DATASETS / "lung_tumour_msd"
    folder.mkdir(parents=True, exist_ok=True)
    dataset, ids = MSD_TUMOURS
    for case in ids:
        for kind, sub in (("IMG", "imagesTr"), ("TUMOUR", "labelsTr")):
            target = folder / f"{kind}_lung_{case}.nii.gz"
            if not target.exists():               # stored uncompressed on Kaggle
                source = _fetch(dataset, f"Task06_Lung/{sub}/lung_{case}.nii")
                with open(source, "rb") as fin, gzip.open(target, "wb", compresslevel=4) as fout:
                    shutil.copyfileobj(fin, fout)
            print("ok", target.relative_to(config.ROOT_DIR))


if __name__ == "__main__":
    main()
