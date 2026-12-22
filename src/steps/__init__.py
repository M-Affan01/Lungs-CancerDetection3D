"""List of all assignment steps, in order.

Each step lives in its own file:  stepN_<what_it_does>.py
and provides the same things:

    SUMMARY, EXPLANATION, MATLAB_CODE   text shown in the app
    REQUIRES, PRODUCES                  result names it needs / creates (I, J, K ...)
    run(results)    -> dict             does the image processing
    plot(figure, results)               draws the output
    stats(results)  -> [(label, value, hint)]  numbers shown in the Statistics card
                                               (hint = tooltip, optional)

Optional extras a step can provide:

    PARAMS              settings the user can change in the app's Settings card
                        [{"name", "label", "default", "options": [(value, text)]}]
                        -> run(results, params) receives {name: value}
    matlab_code(params) MATLAB code that matches the chosen settings
    VIEWS               names of alternative views, e.g. ["Compare", "Difference"]
                        -> plot(figure, results, view) receives the chosen one

Step 1 has load(path) instead of run(), because it starts from a file.
A step with "page" has its own screen instead of a module (step 9, 3D Lung
Modeling, works on whole CT scans, see src/gui/ct3d_panel.py). A step with
module=None and no page shows as locked ("coming soon") in the sidebar.
"""

from src.steps import (
    step1_load_image, step2_histogram, step3_median_filter, step4_contrast,
    step5_enhanced_histogram, step6_segmentation,
    step7_morphology, step8_features_svm,
)

STEPS = [
    {"number": 1, "title": "Input Grayscale Image",    "stage": "Data collection", "module": step1_load_image},
    {"number": 2, "title": "Original Histogram",       "stage": "Data collection", "module": step2_histogram},
    {"number": 3, "title": "Median Filter",            "stage": "Pre-processing",  "module": step3_median_filter},
    {"number": 4, "title": "Contrast Enhancement",     "stage": "Pre-processing",  "module": step4_contrast},
    {"number": 5, "title": "Enhanced Histogram",       "stage": "Pre-processing",  "module": step5_enhanced_histogram},
    {"number": 6, "title": "Segmentation (Otsu)",      "stage": "Segmentation",    "module": step6_segmentation},
    {"number": 7, "title": "Morphological Operations", "stage": "Segmentation",    "module": step7_morphology},
    {"number": 8, "title": "Feature Extraction & SVM", "stage": "Classification",  "module": step8_features_svm},
    {"number": 9, "title": "3D Lung Modeling",         "stage": "3D analysis",     "module": None,
     "page": "ct3d",
     "summary": "Your picture as a 3D chest model: where the tumour is, its size and what is around it"},
]


def step_that_produces(result_name):
    """Number of the step that creates a result (e.g. 'I' -> 1)."""
    for step in STEPS:
        if step["module"] and result_name in step["module"].PRODUCES:
            return step["number"]
    return None
