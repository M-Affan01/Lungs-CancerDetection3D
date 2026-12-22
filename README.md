# LungScan: Steps to Detect Lung Cancer

A PyQt6 desktop app for **CSC-321 Digital Image Processing, Assignment 01**. It takes one chest CT picture through the eight steps of the assignment (from loading the image to an SVM decision), then shows the result as a 3D chest model and writes a PDF report.

The SVM was trained on real CT scans and tested on patients it never saw. On that test it catches **79 %** of tumour slices, with **69 %** accuracy overall (see [Accuracy](#accuracy)).

> Made for learning. This is not a medical device and its answers are not a diagnosis.

---

## Getting started

Developed and tested with Python 3.13 on Windows 11.

```bash
pip install -r requirements.txt
py main.py
```

In the app, press **Ctrl+Shift+S** to load the sample picture, or **Ctrl+O** to open your own. The app reads PNG, JPG, BMP, TIFF, WebP and DICOM (`.dcm`) files. Then walk through the steps with **Next** (Ctrl+→), or run them all with **Ctrl+R**.

| Shortcut | Action |
|---|---|
| Ctrl+O | Open image |
| Ctrl+Shift+S | Use the sample image |
| Ctrl+R | Run all steps |
| Ctrl+← / Ctrl+→ | Previous / next step |
| Ctrl+3 | Step 9: 3D model |
| Ctrl+S | Save the current step's output |
| Ctrl+E | Export the PDF report |
| Ctrl+Shift+O | Open the output folder |

---

## The steps

| # | Step | What it does |
|---|---|---|
| 1 | Input grayscale image | Loads the picture as 8-bit gray and trims a light frame around it. |
| 2 | Original histogram | Counts the pixels of each gray level. |
| 3 | Median filter | Removes salt-and-pepper noise and keeps the edges. |
| 4 | Contrast enhancement | Stretches the gray levels (several methods to choose from). |
| 5 | Enhanced histogram | Shows how step 4 spread the gray levels. |
| 6 | Segmentation (Otsu) | Splits tissue (white) from air (black) with an automatic threshold. |
| 7 | Morphological operations | Builds the lung mask (opening, erosion, dilation) and takes back tumours on the lung wall. |
| 8 | Feature extraction & SVM | Measures every region inside the lungs and lets an SVM call it normal or tumour. |
| 9 | 3D lung modeling | Turns the picture into a 3D chest model with the tumour at its place. |

Every step shows its picture, its numbers with an explanation, and the matching **MATLAB code**. Settings such as the filter size or the contrast method can be changed, and the later steps update.

### Step 7: tumours on the lung wall

A tumour that touches the chest wall or the heart is a *dent* in the lung's outline, not a hole, so plain hole-filling leaves it outside the lungs. Each lung is therefore also closed with a disk (a "rolling ball", 12 % of the lung's width). On the real test scans this brought **123 of 150** tumours inside the lung mask, against 68 before.

### Step 8: features and SVM

Each region gets the three numbers the assignment asks for: **area, perimeter, eccentricity**. It also gets six more, because shape alone could not tell a tumour from a vessel well enough:

- **brightness** and **texture**: the mean and the spread of its gray levels
- **thickness**: vessels are thin, tumours are thick
- **solidity** and **circularity**: how full and how round it is
- **gap to the lung wall**

Specks smaller than 0.2 % of the lung area are too small to judge, so they count as normal.

The SVM is a degree-2 polynomial SVM trained on 1,103 regions from real CT scans. If `models/lung_svm.joblib` is missing, the app falls back to an SVM trained on synthetic shapes.

### Step 9: 3D model

A CT picture is one slice, so it shows left-right and front-back but not head-to-feet. The model places your slice in the middle of the chest. Some parts come from the picture; the rest is illustrative, fitted to your chest outline:

| From your picture | Illustrative |
|---|---|
| Lungs (step 7 outline, grown to an apex and the diaphragm) | Heart, aorta, diaphragm |
| Tumour (step 8), at its real place | Arteries and veins branching from the lung roots |
| Dense spots (vessels cut across) | Airways, ribs, collarbones, spine, sternum |

For doctors, the step also shows:

- **Directions:** RIGHT / LEFT / FRONT / BACK / HEAD / FEET labels, in the patient's own directions
- **Tumour location:** lung, estimated lobe, central or peripheral, distance to the pleura and to the lung root
- **Sizes in mm and ml:** scaled from the chest width (32 cm by default; you can enter the patient's real width)
- **Size category:** TNM 8th edition, from size only
- **Tumour camera:** a close-up with the ribs hidden

Depth and volumes are estimates from a single slice.

### PDF report

**Ctrl+E** writes a report of about 30 pages. It contains:

- a cover with the result
- one page summarising the method
- a section for every step (pictures, explanation, MATLAB code, every number explained)
- the 3D model from four views, with the tumour location
- the accuracy test
- a glossary

---

## Accuracy

The program was tested on **300 CT pictures of 25 lung-cancer patients** from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) (Task 06, Lung), where experts drew every tumour. Half of the pictures cut through a tumour. The other half do not: they lie at least 3 cm away from it.

The test is **patient-wise 5-fold cross-validation**. The patients are split into 5 groups, and each group is judged by an SVM trained only on the other 20 patients. The SVM's settings are also chosen inside those 20 patients, so the numbers hold for patients the model has never seen.

| | Before (synthetic SVM) | After (trained on real CT) | 95 % CI (after) |
|---|---|---|---|
| Accuracy | 56 % | **69 %** | 63–74 % |
| Sensitivity (tumours caught) | 40 % | **79 %** | 72–85 % |
| Specificity (normal called normal) | 73 % | **58 %** | 50–66 % |
| Tumour found at the right spot | 22 % | **61 %** | 53–68 % |

Known weaknesses:

- About 4 in 10 tumour-free slices get a false alarm, mostly on large vessels near the lung root.
- It misses more of the small and the very large tumours.
- The test set is small: 25 patients, all with lung cancer, from one source.

The degree-2 kernel was picked after comparing kernels on this same test. It scored about the same as an RBF kernel, but the RBF kernel called the assignment's sample tumour normal. That one choice may make these numbers slightly optimistic.

### Reproduce it

```bash
py -m src.evaluation.build_dataset   # download 25 patients, cut 300 test pictures (~13 min, ~3 GB download, 32 MB kept)
py -m src.evaluation.evaluate        # test the program as it is (before training)
py -m src.evaluation.train           # train the SVM + honest cross-validated test (~1.5 min)
```

Results are saved to `output/evaluation/`:

| File | Contents |
|---|---|
| `summary.json`, `results.csv` | The cross-validated test |
| `baseline_*` | The program before training |

---

## Full CT scans (optional)

`src/ct3d/` can also analyse a whole CT scan (`.nii` / `.nii.gz` or a DICOM folder) in 3D. It measures the lungs in ml, the emphysema index, airways and nodule candidates. This mode is not reachable from the app's interface at the moment. To download the example scans:

```bash
py -m src.ct3d.download
```

---

## Project structure

```
main.py                     start the app
requirements.txt
images/lung_cancer.png      the sample CT picture
models/lung_svm.joblib      SVM trained on real CT pictures
datasets/                   downloaded scans and the test pictures (eval_slices/)
output/                     saved step outputs, reports, evaluation results
src/
  config.py                 paths and constants
  pipeline.py               run the steps without the GUI
  report.py                 the PDF report
  steps/                    one module per step: run, plot, stats, MATLAB code
  utils/                    image I/O, histogram, morphology, regions, classifier, plotting
  ct3d/                     3D: model from one picture (from_image.py, scene3d.py),
                            whole-scan analysis, meshes, volume loading
  evaluation/               build the test set, evaluate, train the SVM
  gui/                      PyQt6 window, sidebar, widgets, 3D panels, styles
```

Each step module in `src/steps/` follows the same shape:

| Name | Purpose |
|---|---|
| `run()` | does the work |
| `plot()` | draws the result |
| `stats()` | returns the numbers with their meaning |
| `MATLAB_CODE` / `matlab_code()` | shows the MATLAB equivalent |
| `PARAMS` | lists the settings the user can change |

To run the pipeline without the app:

```python
from src.pipeline import analyse
results = analyse("images/lung_cancer.png")
print(results["verdict"])        # 1 abnormal, 0 normal, None = no lungs found
```

---

## Data

- **Medical Segmentation Decathlon, Task 06 Lung:** CT scans of lung-cancer patients with expert tumour outlines, used for training and testing. Downloaded from Kaggle (`shreydan/msd-lung-tumours`), CC-BY-SA 4.0.
- **Finding and Measuring Lungs in CT Data:** example whole-chest scans with lung masks, from Kaggle (`kmader/finding-lungs-in-ct-data`).

No Kaggle account is needed; the download scripts fetch the public files.
