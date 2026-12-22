"""PDF report of a full run, written for readers without an image-processing
background.

    Cover      result, key numbers, the scan and the detected region
    Summary    the pipeline as a diagram, and every step in one line
    Steps      per step: what it does in simple words, every figure with a
               "how to read it" caption, the method in detail, the MATLAB code,
               and every number with its meaning
    Glossary   the technical words in plain English

Pages are A4 matplotlib figures. A small layout engine (ReportWriter) places
blocks from top to bottom and starts a new page when a block does not fit.
Figures are drawn by the same plot functions as the app.
"""

import html
import re
import textwrap
from datetime import datetime

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.pipeline import default_params
from src.steps import STEPS
from src.utils.plotting import show_gray, show_overlay

# ---------------------------------------------------------------- look
PAGE_W, PAGE_H = 8.27, 11.69          # A4 portrait, inches
MARGIN = 0.7
CONTENT_W = PAGE_W - 2 * MARGIN
TOP, BOTTOM = 0.75, 0.8               # room for the running header / footer

NAVY = "#0f172a"
INK = "#1e293b"
BODY = "#334155"
MUTED = "#64748b"
LINE = "#e2e8f0"
SOFT = "#f8fafc"
ACCENT = "#2563eb"
ACCENT_SOFT = "#eff6ff"
MONO = ["Consolas", "DejaVu Sans Mono", "monospace"]
STATUS = {   # verdict -> (colour, soft background, word, plain explanation)
    1: ("#dc2626", "#fef2f2", "ABNORMAL",
        "The computer found a bright, compact region inside a lung that has the size "
        "and shape of a tumour. The scan is classified as cancerous (abnormal)."),
    0: ("#16a34a", "#f0fdf4", "NORMAL",
        "Every bright region inside the lungs looks like a normal structure (a blood "
        "vessel or a tiny speck). No tumour-like region was found."),
    None: ("#64748b", "#f1f5f9", "NO LUNGS FOUND",
           "The program could not find the lungs in this picture, so it made no "
           "decision. Check that the picture is a chest CT scan."),
}

# ---------------------------------------------------------------- plain-language text
SIMPLE = {
    1: "The CT scan is opened and turned into a grayscale picture. Every pixel (tiny "
       "square of the picture) gets one number from 0 (black) to 255 (white). Air in the "
       "lungs is dark, body tissue and bone are bright, and a tumour shows up as a bright "
       "patch inside a dark lung.",
    2: "A histogram counts how many pixels have each brightness. A chest CT gives two "
       "'hills': a dark hill for the lungs and the air around the body, and a bright hill "
       "for tissue and bone. The empty valley between the hills is what later lets the "
       "computer tell lungs and tissue apart.",
    3: "Scans often contain tiny random dots, called noise. The median filter looks at "
       "every pixel together with its neighbours, sorts their values and keeps the middle "
       "one. A single wrong dot is never the middle value, so it disappears, while real "
       "edges stay sharp (unlike blurring).",
    4: "The lungs are very dark, so the details inside them are hard to see. This step "
       "changes the brightness with a curve: dark values are lifted a lot and bright "
       "values only a little. Small structures inside the lungs, such as a tumour, become "
       "easier to see.",
    5: "This is the histogram again, now of the enhanced picture. Comparing it with the "
       "original shows exactly what the contrast step did: the hills moved and changed "
       "shape. The two hills must still be separated, because the next step depends on it.",
    6: "Now every pixel is sorted into one of two groups: air (black) or tissue (white). "
       "Otsu's method tries every possible dividing brightness and picks the one that "
       "separates the two hills of the histogram best. The result is a black-and-white "
       "picture called a binary image.",
    7: "The black-and-white picture is still rough. First the two lungs are picked out "
       "(the dark areas inside the body) and their holes are filled. Then a rectangular "
       "'stamp', the structuring element, reshapes them: erosion shrinks shapes, dilation "
       "grows them back. Doing both (opening) smooths the outline into a clean lung mask. "
       "The biggest bright blob inside the lungs is the tumour candidate.",
    8: "Three numbers describe the shape of each bright region inside the lungs: its area "
       "(size), its perimeter (length of its outline) and its eccentricity (0 = round, "
       "close to 1 = long and thin). Six more describe its brightness, texture, thickness, "
       "fullness, roundness and distance to the lung wall. An SVM, a machine-learning "
       "model, learned from 1,100 regions of real CT scans of 25 lung-cancer patients "
       "where the border between 'normal' (mostly vessels) and 'tumour' lies, and it "
       "checks every region of this picture.",
}

HOW_TO_READ = {
    (1, None): "The two large dark areas are the lungs. Anything bright inside them is "
               "worth a closer look.",
    (2, None): "Left: the scan. Right: its histogram. The labelled dots are the tops of the "
               "two hills (lungs and tissue); the dashed line marks the average brightness.",
    (3, "Compare"): "Before (left) and after (right). They should look almost the same: "
                    "noise is removed without losing detail.",
    (3, "Difference"): "Where the filter changed the picture. White = unchanged, dark blue = "
                       "changed the most (mostly tiny specks and sharp edges).",
    (4, "Compare"): "Before (left) and after (right). The right picture is brighter and the "
                    "lung details are easier to see.",
    (4, "Curve"): "Each input brightness (bottom axis) becomes an output brightness (left "
                  "axis). Where the blue curve is above the dashed line, pixels got brighter.",
    (5, "Enhanced"): "Histogram of the enhanced picture with its two hills labelled.",
    (5, "Before vs after"): "Gray = original histogram, blue = after enhancement. The shift "
                            "of the hills shows how the brightness changed.",
    (5, "Cumulative"): "Share of pixels at or below each brightness. A perfectly even "
                       "histogram would follow the dashed diagonal.",
    (6, "Compare"): "Left: the enhanced picture. Right: the binary image (white = tissue, "
                    "black = air).",
    (6, "Overlay"): "The white part of the binary image painted in blue over the picture, to "
                    "check that it covers tissue and not the lungs.",
    (6, "Threshold"): "The histogram split at Otsu's threshold (dashed line): the gray part "
                      "becomes black, the blue part becomes white.",
    (7, "Opening"): "From the binary image (left) the lungs are picked out (middle) and "
                    "smoothed by opening (right).",
    (7, "Erode → Dilate"): "Opening in two moves: erosion shrinks the lungs (middle), "
                           "dilation grows them back (right) without the small bumps.",
    (7, "Lung mask & tumour"): "The final lung mask, the extracted tumour candidate, and "
                               "the candidate painted in blue on the picture.",
    (8, "Features"): "Blue outline = the boundary whose length is the perimeter. Dashed "
                     "ellipse = an oval with the same spread as the region; how stretched it "
                     "is gives the eccentricity.",
    (8, "Classification"): "Dots are the training examples (gray = normal, blue = abnormal). "
                           "Diamonds are the regions of this scan, filled with the SVM's "
                           "decision.",
}

GLOSSARY = [
    ("Sensitivity", "Of all pictures with a tumour, the share the program called abnormal."),
    ("Specificity", "Of all pictures without a tumour, the share the program called normal."),
    ("Cross-validation", "Testing a trained model fairly: the data is split into groups and "
     "each group is judged by a model trained on the other groups only."),
    ("Axial slice", "A CT picture across the body, as if seen from the feet."),
    ("Pleura", "The thin lining around each lung and inside the chest wall."),
    ("Hilum (lung root)", "Where the main bronchus and the big vessels enter a lung."),
    ("Lobe", "A large part of a lung: the right lung has three, the left lung two."),
    ("TNM / T category", "The standard staging of lung cancer; T describes the tumour "
     "itself, first of all its size (T1a up to 1 cm … T4 over 7 cm)."),
    ("Pixel", "One tiny square of a digital picture. It holds one brightness number."),
    ("Gray level", "The brightness of a pixel: 0 is black, 255 is white."),
    ("Histogram", "A chart that counts how many pixels have each gray level."),
    ("Noise", "Random wrong pixels, often caused by the scanner."),
    ("Median filter", "Replaces every pixel with the middle value of its neighbourhood. "
                      "Removes noise and keeps edges sharp."),
    ("Contrast", "How different the dark and bright parts are. More contrast = details are "
                 "easier to see."),
    ("Gamma (γ)", "Number that sets the shape of the brightness curve. Below 1 brightens dark "
                  "areas, above 1 darkens them."),
    ("Histogram equalization", "Spreads the gray levels so each brightness is used about "
                               "equally often."),
    ("Threshold", "A dividing brightness: pixels above it become white, the rest black."),
    ("Otsu's method", "Picks the threshold automatically, where the dark and bright groups are "
                      "the most different."),
    ("Binary image", "A picture with only two values: black (0) and white (1)."),
    ("Structuring element", "A small shape (here a rectangle) used to reshape white regions."),
    ("Erosion", "Shrinks white regions; anything thinner than the structuring element "
                "disappears."),
    ("Dilation", "Grows white regions."),
    ("Opening", "Erosion followed by dilation: removes small bumps, keeps the big shapes."),
    ("Lung mask", "A binary image in which only the lungs are white."),
    ("Area", "Number of pixels in a region."),
    ("Perimeter", "Length of a region's outline, measured along its boundary pixels."),
    ("Eccentricity", "How stretched a region is: 0 = circle, close to 1 = a thin line."),
    ("SVM", "Support Vector Machine: a machine-learning model that learns the border between "
            "two classes from labelled examples."),
    ("Cross-validation", "Testing a model on examples it did not train on, to estimate its "
                         "accuracy."),
]


def plain_text(rich):
    """The app's rich-text explanations as plain paragraphs."""
    text = re.sub(r"<br\s*/?>", "\n", rich)
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


# ---------------------------------------------------------------- layout engine
def _chars(width_in, size, mono=False):
    """How many characters fit on a line of this width (a safe estimate)."""
    return max(int(width_in * 72 / (size * (0.6 if mono else 0.465))), 10)


def _wrap(text, width_in, size, mono=False):
    lines = []
    for paragraph in str(text).split("\n"):
        lines += textwrap.wrap(paragraph, _chars(width_in, size, mono)) or [""]
    return lines


def _line_h(size, spacing=1.45):
    return size * spacing / 72


class ReportWriter:
    """Places blocks top to bottom on A4 pages (inches measured from the top-left)."""

    def __init__(self, file_name):
        self.file_name = file_name
        self.pages = []
        self.page = None
        self.y = 0.0
        self.running_title = ""

    # ---- pages
    def new_page(self, running_title=None, plain=False):
        page = Figure(figsize=(PAGE_W, PAGE_H), dpi=100)
        page.patch.set_facecolor("white")
        FigureCanvasAgg(page)
        self.pages.append(page)
        self.page = page
        if running_title is not None:
            self.running_title = running_title
        self.y = TOP
        if not plain:
            self.text(MARGIN, 0.4, "LUNGSCAN  ·  CT ANALYSIS REPORT", 7, ACCENT, weight="bold")
            self.text(PAGE_W - MARGIN, 0.4, self.running_title, 7, MUTED, ha="right")
            self.hline(0.56)
            self.y = TOP + 0.1
        return page

    def ensure(self, height):
        if self.y + height > PAGE_H - BOTTOM:
            self.new_page()

    def space(self, height):
        self.y += height

    # ---- primitives (inches from the top-left)
    def text(self, x, y, string, size, colour=BODY, **kwargs):
        kwargs.setdefault("va", "top")
        self.page.text(x, PAGE_H - y, string, fontsize=size, color=colour,
                       transform=self.page.dpi_scale_trans, **kwargs)

    def box(self, x, y, width, height, face, edge="none", radius=0.08, lw=0.8):
        self.page.add_artist(FancyBboxPatch(
            (x, PAGE_H - y - height), width, height,
            boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=face, edgecolor=edge,
            linewidth=lw, transform=self.page.dpi_scale_trans))

    def hline(self, y, x0=MARGIN, x1=PAGE_W - MARGIN, colour=LINE, lw=0.8):
        self.page.add_artist(FancyArrowPatch(
            (x0, PAGE_H - y), (x1, PAGE_H - y), arrowstyle="-", color=colour, linewidth=lw,
            transform=self.page.dpi_scale_trans))

    def picture(self, rgba, x, y, width):
        height = width * rgba.shape[0] / rgba.shape[1]
        axes = self.page.add_axes([x / PAGE_W, 1 - (y + height) / PAGE_H,
                                   width / PAGE_W, height / PAGE_H])
        axes.imshow(rgba)
        axes.axis("off")
        axes.set_zorder(5)          # above the frame box drawn behind it
        return height

    # ---- blocks
    def heading(self, string, size=14, kicker=None, gap=0.1):
        height = (0.2 if kicker else 0) + _line_h(size, 1.2) + gap
        self.ensure(height + 0.5)          # never leave a heading alone at the page end
        if kicker:
            self.text(MARGIN, self.y, kicker.upper(), 7.5, ACCENT, weight="bold")
            self.y += 0.2
        self.text(MARGIN, self.y, string, size, NAVY, weight="bold")
        self.y += _line_h(size, 1.2) + gap

    def paragraph(self, string, size=9.5, colour=BODY, width=CONTENT_W, x=MARGIN, gap=0.1):
        lines = _wrap(string, width, size)
        # split long text over pages a few lines at a time
        while lines:
            room = int((PAGE_H - BOTTOM - self.y) / _line_h(size))
            if room < 2:
                self.new_page()
                continue
            chunk, lines = lines[:room], lines[room:]
            self.text(x, self.y, "\n".join(chunk), size, colour, linespacing=1.45)
            self.y += len(chunk) * _line_h(size)
        self.y += gap

    def callout(self, title, string, face=ACCENT_SOFT, edge=ACCENT, size=9.8):
        lines = _wrap(string, CONTENT_W - 0.55, size)
        height = 0.46 + len(lines) * _line_h(size) + 0.14
        self.ensure(height + 0.05)
        self.box(MARGIN, self.y, CONTENT_W, height, face)
        self.box(MARGIN, self.y, 0.07, height, edge, radius=0.03)
        self.text(MARGIN + 0.3, self.y + 0.2, title.upper(), 7.5, edge, weight="bold")
        self.text(MARGIN + 0.3, self.y + 0.44, "\n".join(lines), size, INK, linespacing=1.45)
        self.y += height + 0.22

    def figure(self, rgba, label, caption):
        height = CONTENT_W * rgba.shape[0] / rgba.shape[1]
        lines = _wrap(caption, CONTENT_W - 0.1, 8.6)
        total = height + 0.36 + len(lines) * _line_h(8.6) + 0.22
        self.ensure(total)
        self.box(MARGIN, self.y, CONTENT_W, height, "white", edge=LINE)
        self.picture(rgba, MARGIN + 0.03, self.y + 0.03, CONTENT_W - 0.06)
        self.y += height + 0.12
        self.text(MARGIN, self.y, label, 8.2, ACCENT, weight="bold")
        self.y += 0.22
        self.text(MARGIN, self.y, "\n".join(lines), 8.6, BODY, linespacing=1.45)
        self.y += len(lines) * _line_h(8.6) + 0.26

    def code(self, string, size=7.6):
        width = CONTENT_W - 0.4
        lines = []
        for line in string.split("\n"):
            lines += textwrap.wrap(line, _chars(width, size, mono=True),
                                   subsequent_indent="    ", drop_whitespace=False) or [""]
        height = len(lines) * _line_h(size, 1.45) + 0.32
        self.ensure(height + 0.05)
        self.box(MARGIN, self.y, CONTENT_W, height, NAVY)
        renderer = self.page.canvas.get_renderer()
        for index, line in enumerate(lines):
            y = self.y + 0.16 + index * _line_h(size, 1.45)
            split = line.find("%")
            program, note = (line, "") if split < 0 else (line[:split], line[split:])
            x = MARGIN + 0.2
            if program.strip():
                drawn = self.page.text(x, PAGE_H - y, program, fontsize=size, color="#e2e8f0",
                                       family=MONO, va="top",
                                       transform=self.page.dpi_scale_trans)
                # measure the real width, so the comment starts right after the code
                x += drawn.get_window_extent(renderer).width / self.page.dpi
            elif program:
                x += len(program) * size * 0.55 / 72
            if note:   # comments in a quieter colour
                self.text(x, y, note, size, "#94a3b8", family=MONO)
        self.y += height + 0.22

    def table(self, header, rows, widths, sizes=(8.5, 8.5, 8.3)):
        """Rows of wrapped text cells under a dark header row; breaks across pages."""
        def draw_header():
            self.box(MARGIN, self.y, CONTENT_W, 0.32, NAVY, radius=0.05)
            x = MARGIN + 0.14
            for title, width in zip(header, widths):
                self.text(x, self.y + 0.1, title.upper(), 7.2, "white", weight="bold")
                x += width
            self.y += 0.38

        self.ensure(0.38 + 0.45)
        draw_header()
        for index, row in enumerate(rows):
            cells = [_wrap(cell, width - 0.24, size)
                     for cell, width, size in zip(row, widths, sizes)]
            height = max(len(c) * _line_h(s) for c, s in zip(cells, sizes)) + 0.16
            if self.y + height > PAGE_H - BOTTOM:
                self.new_page()
                draw_header()
            if index % 2 == 0:
                self.box(MARGIN, self.y - 0.03, CONTENT_W, height, SOFT, radius=0.04)
            x = MARGIN + 0.14
            for column, (lines, width, size) in enumerate(zip(cells, widths, sizes)):
                bold = column < 2 and len(widths) > 2 or column == 0
                self.text(x, self.y + 0.05, "\n".join(lines), size,
                          INK if column < 2 else BODY, weight="bold" if bold else "normal",
                          linespacing=1.45)
                x += width
            self.y += height + 0.02
        self.y += 0.18

    def tiles(self, items, columns=4, height=0.86):
        """Big-number tiles: [(label, value, note)]."""
        gap = 0.14
        width = (CONTENT_W - gap * (columns - 1)) / columns
        rows = -(-len(items) // columns)
        self.ensure(rows * (height + gap))
        for index, (label, value, note) in enumerate(items):
            x = MARGIN + (index % columns) * (width + gap)
            y = self.y + (index // columns) * (height + gap)
            self.box(x, y, width, height, SOFT, edge=LINE)
            self.text(x + 0.15, y + 0.13, label.upper(), 6.8, MUTED, weight="bold")
            self.text(x + 0.15, y + 0.3, value, 15, NAVY, weight="bold")
            self.text(x + 0.15, y + 0.63, note, 6.8, MUTED)
        self.y += rows * (height + gap) + 0.1

    # ---- output
    def finish(self, path, title):
        total = len(self.pages)
        for number, page in enumerate(self.pages, start=1):
            self.page = page
            self.hline(PAGE_H - 0.55)
            self.text(MARGIN, PAGE_H - 0.45, f"{self.file_name}  ·  CSC-321 Digital "
                      "Image Processing, Assignment 01", 7, MUTED)
            self.text(PAGE_W - MARGIN, PAGE_H - 0.45, f"Page {number} of {total}", 7,
                      MUTED, ha="right")
        with PdfPages(path) as pdf:
            for page in self.pages:
                pdf.savefig(page)
            info = pdf.infodict()
            info["Title"] = title
            info["Subject"] = "CSC-321 Digital Image Processing, Assignment 01"
        return total


# ---------------------------------------------------------------- figures
def render_view(module, results, view, size=(7.4, 3.3), dpi=170):
    """Draw one view exactly as the app does, and return it as an RGBA picture."""
    figure = Figure(figsize=size, dpi=dpi, layout="constrained")
    figure.patch.set_facecolor("white")
    FigureCanvasAgg(figure)
    if view is None:
        module.plot(figure, results)
    else:
        module.plot(figure, results, view)
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())


def _render(draw, size=(3.3, 2.65), dpi=170):
    figure = Figure(figsize=size, dpi=dpi, layout="constrained")
    figure.patch.set_facecolor("white")
    FigureCanvasAgg(figure)
    draw(figure.add_subplot(111))
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())


# ---------------------------------------------------------------- sections
def _cover(writer, results):
    writer.new_page("Overview", plain=True)
    verdict = results.get("verdict")
    colour, soft, word, meaning = STATUS[verdict]

    # dark title band
    writer.box(0, 0, PAGE_W, 3.05, NAVY, radius=0)
    writer.box(0, 3.05, PAGE_W, 0.06, ACCENT, radius=0)
    writer.text(MARGIN, 0.72, "LUNGSCAN  ·  CT ANALYSIS REPORT", 8.5, "#93c5fd", weight="bold")
    writer.text(MARGIN, 1.05, "Lung Cancer Detection", 28, "white", weight="bold")
    writer.text(MARGIN, 1.6, "From a chest CT scan to a normal / abnormal decision, "
                "step by step", 11.5, "#cbd5e1")
    height, width = results["I"].shape
    meta = [("Image", results.get("file_name", "image")), ("Size", f"{width} × {height} px"),
            ("Date", f"{datetime.now():%d %B %Y}"), ("Course", "CSC-321 · Assignment 01")]
    for index, (label, value) in enumerate(meta):
        x = MARGIN + index * (CONTENT_W / 4)
        writer.text(x, 2.25, label.upper(), 7, "#94a3b8", weight="bold")
        writer.text(x, 2.45, value if len(value) <= 24 else value[:23] + "…", 9.5, "white",
                    weight="bold")
    writer.y = 3.45

    # result card: colour + icon + word (never colour alone)
    lines = _wrap(meaning, CONTENT_W - 1.1, 10)
    card_h = 0.95 + len(lines) * _line_h(10)
    writer.box(MARGIN, writer.y, CONTENT_W, card_h, soft, edge=colour, lw=1.4, radius=0.12)
    writer.box(MARGIN + 0.25, writer.y + 0.28, 0.44, 0.44, colour, radius=0.22)
    symbol = {1: "!", 0: "✓", None: "?"}[verdict]
    writer.text(MARGIN + 0.47, writer.y + 0.5, symbol, 15, "white", weight="bold",
                ha="center", va="center")
    writer.text(MARGIN + 0.9, writer.y + 0.22, "RESULT", 7.5, colour, weight="bold")
    writer.text(MARGIN + 0.9, writer.y + 0.4, word, 20, NAVY, weight="bold")
    writer.text(MARGIN + 0.9, writer.y + 0.84, "\n".join(lines), 10, INK, linespacing=1.45)
    writer.y += card_h + 0.25

    # key numbers
    features = results.get("features")
    regions = results.get("regions", [])
    if features:
        abnormal = sum(1 for _f, label, _s in regions if label)
        best = max((score for _f, _l, score in regions), default=0.0)
        writer.tiles([
            ("Area", f"{features['area']:,} px", "size of the region"),
            ("Perimeter", f"{features['perimeter']:.2f}", "length of its outline"),
            ("Eccentricity", f"{features['eccentricity']:.4f}", "0 = round, 1 = thin line"),
            ("SVM score", f"{best:+.2f}", f"above 0 = abnormal ({abnormal}/{len(regions)})"),
        ])

    # pictures
    gap = 0.2
    width = (CONTENT_W - gap) / 2
    pictures = [_render(lambda axes: show_gray(axes, results["I"], "The CT scan"))]
    if "tumour" in results:
        pictures.append(_render(lambda axes: show_overlay(
            axes, results["S"], results["tumour"], "Tumour candidate (blue)")))
    tallest = 0
    for index, picture in enumerate(pictures):
        x = MARGIN + index * (width + gap)
        height = width * picture.shape[0] / picture.shape[1]
        writer.box(x, writer.y, width, height, "white", edge=LINE)
        writer.picture(picture, x + 0.03, writer.y + 0.03, width - 0.06)
        tallest = max(tallest, height)
    writer.y += tallest + 0.3

    writer.callout("How to read this report",
                   "Page 2 shows the whole method on one page. After that, every step has "
                   "its own section: what it does in simple words, the pictures with a note "
                   "on what to look at, the MATLAB code, and every number with its meaning. "
                   "Technical words are explained in the glossary at the end. Made for "
                   "learning purposes: this report is not a medical diagnosis.")


def _key_result(number, results):
    """One line: what this step found for this image."""
    from src.steps.step4_contrast import describe
    from src.utils.histogram import find_peaks
    if number == 1:
        height, width = results["I"].shape
        return f"{width} × {height} px, average brightness {results['I'].mean():.0f}"
    if number == 2:
        dark, bright = find_peaks(results["I_hist"])
        return f"Lung hill at {dark}, tissue hill at {bright}"
    if number == 3:
        size = results["J_params"]["size"]
        return f"{size} × {size} window, {results['J_params']['padding']} padding"
    if number == 4:
        return (f"{describe(results['K_params'])}: average brightness "
                f"{results['J'].mean():.0f} → {results['K'].mean():.0f}")
    if number == 5:
        dark, bright = find_peaks(results["K_hist"])
        return f"Hills now at {dark} and {bright}"
    if number == 6:
        return (f"Threshold {results['level'] * 255:g} (level {results['level']:.4f}), "
                f"{results['BW'].mean() * 100:.0f} % white")
    if number == 7:
        rows, cols = results["SE"]
        return f"{rows} × {cols} rectangle; tumour candidate {int(results['tumour'].sum()):,} px"
    if number == 8:
        return STATUS[results.get("verdict")][2].capitalize()
    if number == 9:
        if results.get("verdict") == 1:
            return "3D model with the tumour placed in it (page of step 9)"
        return "3D model of the lungs (page of step 9)"
    return ""


def _flow_diagram(writer):
    """The five stages of the assignment as connected boxes."""
    stages = [("Data\ncollection", "Steps 1–2"), ("Pre-\nprocessing", "Steps 3–5"),
              ("Segmen-\ntation", "Steps 6–7"), ("Feature\nextraction", "Step 8"),
              ("Classifi-\ncation", "Step 8 · SVM")]
    gap = 0.28
    width = (CONTENT_W - gap * (len(stages) - 1)) / len(stages)
    height = 0.98
    writer.ensure(height + 0.3)
    for index, (name, steps) in enumerate(stages):
        x = MARGIN + index * (width + gap)
        last = index == len(stages) - 1
        writer.box(x, writer.y, width, height, NAVY if last else ACCENT_SOFT,
                   edge=NAVY if last else "#bfdbfe", radius=0.1)
        writer.text(x + width / 2, writer.y + 0.17, name, 9, "white" if last else NAVY,
                    weight="bold", ha="center", linespacing=1.15)
        writer.text(x + width / 2, writer.y + 0.72, steps, 7, "#cbd5e1" if last else MUTED,
                    ha="center")
        if not last:
            y = PAGE_H - writer.y - height / 2
            writer.page.add_artist(FancyArrowPatch(
                (x + width + 0.03, y), (x + width + gap - 0.03, y), arrowstyle="-|>",
                mutation_scale=10, color=ACCENT, linewidth=1.4,
                transform=writer.page.dpi_scale_trans))
    writer.y += height + 0.4


def _summary(writer, results):
    writer.new_page("Summary")
    writer.heading("The method at a glance", 18, kicker="Summary")
    writer.paragraph("The program follows the five stages of the assignment. Each stage "
                     "prepares the picture for the next one, until a machine-learning model "
                     "makes the final decision.", 10)
    writer.space(0.12)
    _flow_diagram(writer)
    writer.heading("Every step in one line", 13)
    rows = [(f"{step['number']}. {step['title']}", _key_result(step["number"], results),
             step["module"].SUMMARY if step["module"] else step["summary"]) for step in STEPS]
    writer.table(("Step", "Result for this scan", "What it does"), rows,
                 (1.95, 2.3, CONTENT_W - 4.25), sizes=(8.5, 8.3, 8.3))


def _step_section(writer, step, results, params):
    number, module = step["number"], step["module"]
    writer.new_page(f"Step {number} · {step['title']}")
    # step header: number badge, stage, title, one-line summary
    writer.box(MARGIN, writer.y, 0.64, 0.64, ACCENT, radius=0.32)
    writer.text(MARGIN + 0.32, writer.y + 0.32, str(number), 18, "white", weight="bold",
                ha="center", va="center")
    writer.text(MARGIN + 0.88, writer.y + 0.03, f"STEP {number} OF {len(STEPS)}  ·  "
                f"{step['stage'].upper()}", 7.5, ACCENT, weight="bold")
    writer.text(MARGIN + 0.88, writer.y + 0.22, step["title"], 19, NAVY, weight="bold")
    writer.y += 0.86
    writer.paragraph(module.SUMMARY, 10.5, MUTED, gap=0.14)

    writer.callout("In simple words", SIMPLE.get(number, plain_text(module.EXPLANATION)))

    views = getattr(module, "VIEWS", None) or [None]
    for index, view in enumerate(views, start=1):
        label = f"FIGURE {number}.{index}" + (f"  ·  {view.upper()}" if view else "")
        writer.figure(render_view(module, results, view), label,
                      "How to read it: " + HOW_TO_READ.get((number, view), ""))

    writer.heading("The method in detail", 12.5, gap=0.08)
    writer.paragraph(plain_text(module.EXPLANATION), 9, BODY, gap=0.16)

    writer.heading("MATLAB code", 12.5, gap=0.1)
    if hasattr(module, "matlab_code"):
        try:
            code = module.matlab_code(params, results)
        except TypeError:
            code = module.matlab_code(params)
    else:
        code = module.MATLAB_CODE
    writer.code(code)

    writer.heading("The numbers, explained", 12.5, gap=0.1)
    rows = [(str(item[0]), str(item[1]), item[2] if len(item) > 2 and item[2] else "")
            for item in module.stats(results)]
    writer.table(("Number", "Value", "What it means"), rows, (1.55, 1.5, CONTENT_W - 3.05))


# ---------------------------------------------------------------- step 9: 3D model
_COLOUR_NAMES = {
    "right_lung": "pink, see-through", "left_lung": "pink, see-through", "tumour": "violet",
    "arteries": "blue", "veins": "red", "heart": "dark red", "aorta": "red",
    "airways": "ivory, with rings", "bones": "ivory", "diaphragm": "muscle red, see-through",
    "chest": "skin, faint",
}
_FROM_PICTURE = {"right_lung", "left_lung", "tumour"}


def _model3d(results, progress=lambda text, fraction: None):
    """The step-9 model: the one the app built, or a new one."""
    from src.ct3d.from_image import reconstruct
    model = results.get("model3d")
    if model is not None and model.get("source") is results.get("BW1"):
        return model
    return reconstruct(results, progress)


def _model_views(model, mm):
    """Four views of the 3D model in one picture (2 x 2)."""
    from src.ct3d.scene3d import snapshot, tumour_tag
    tag = tumour_tag(mm) if "tumour_mm" in mm else None
    views = [("angle", "3D view, from the front-left and above"),
             ("tumour" if tag else "side", "Close-up of the tumour (ribs hidden)" if tag
              else "From the patient's right side"),
             ("front", "From the front, head up (patient's right on the left)"),
             ("slice", "From the feet, like the CT picture")]
    figure = Figure(figsize=(7.4, 5.9), dpi=170, layout="constrained")
    figure.patch.set_facecolor("white")
    FigureCanvasAgg(figure)
    for index, (camera, title) in enumerate(views):
        axes = figure.add_subplot(2, 2, index + 1)
        axes.imshow(snapshot(model, camera, tag, size=(900, 700), font=24))
        axes.set_title(title, fontsize=8.5, color=NAVY, loc="left")
        axes.axis("off")
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())


def _model3d_section(writer, results):
    from src.ct3d.from_image import IMAGE_LAYERS, in_mm
    from src.ct3d.scene3d import location_rows

    model = _model3d(results)
    stats = model["stats"]
    mm = in_mm(stats, results.get("chest_cm", 32.0))
    number = 9
    writer.new_page(f"Step {number} · 3D Lung Modeling")
    writer.box(MARGIN, writer.y, 0.64, 0.64, ACCENT, radius=0.32)
    writer.text(MARGIN + 0.32, writer.y + 0.32, str(number), 18, "white", weight="bold",
                ha="center", va="center")
    writer.text(MARGIN + 0.88, writer.y + 0.03, f"STEP {number} OF {len(STEPS)}  ·  "
                "3D ANALYSIS", 7.5, ACCENT, weight="bold")
    writer.text(MARGIN + 0.88, writer.y + 0.22, "3D Lung Modeling", 19, NAVY, weight="bold")
    writer.y += 0.86
    writer.paragraph("The picture of step 1, after steps 2–8, turned into a 3D model of the "
                     "chest: where the tumour sits, how big it is and what lies around it.",
                     10.5, MUTED, gap=0.14)

    writer.callout("In simple words",
                   "A CT picture is one thin slice of the chest, seen from the feet. It shows "
                   "left-right and front-back, but not head-to-feet. The program puts your "
                   "slice in the middle of the chest and grows the lungs above and below it "
                   "from their outline, places the tumour found by the SVM at its true spot, "
                   "and adds the heart, vessels, airways and bones from normal anatomy so the "
                   "tumour can be seen in its surroundings.")

    writer.figure(_model_views(model, mm), f"FIGURE {number}.1  ·  THE 3D MODEL",
                  "How to read it: the labels RIGHT / LEFT / FRONT / BACK / HEAD / FEET are "
                  "the patient's own directions (a CT picture shows the patient's right on "
                  "its left side). The violet mass is the tumour, with its size and size "
                  "category on the marker. Blue = arteries, red = veins, ivory = bones and "
                  "airways. Lungs are see-through so everything inside them stays visible.")

    if "tumour_mm" in mm:
        writer.heading("The tumour in numbers", 12.5, gap=0.1)
        writer.tiles([
            ("Width", f"{mm['tumour_mm']:.0f} mm", "largest size in the slice"),
            ("Height", f"{mm['tumour_height_mm']:.0f} mm", "head-feet (estimated)"),
            ("Volume", f"{mm['tumour_ml']:.1f} ml", "estimated, 1 ml = 1 cm³"),
            ("Size category", mm["category"], "TNM 8th ed., size only"),
        ])
        writer.heading("Where the tumour is", 12.5, gap=0.1)
        writer.table(("Question", "Answer", "What it means"),
                     location_rows(stats, mm), (1.45, 2.05, CONTENT_W - 3.5))
    else:
        writer.callout("No tumour", "The SVM found no abnormal region in this picture, so "
                       "the model shows only the normal anatomy.", face="#ecfdf5",
                       edge="#059669")

    writer.heading("Sizes of the lungs", 12.5, gap=0.1)
    right, left = stats.get("right_lung_volume", 0), stats.get("left_lung_volume", 0)
    total = right + left or 1
    writer.table(("Number", "Value", "What it means"), [
        ("Scale", f"{mm['scale']:.2f} mm per pixel",
         f"A picture file has no mm scale. Sizes are scaled so the chest is "
         f"{mm['chest_cm']:.1f} cm wide (a typical adult is 32 cm; set in the app)."),
        ("Lung height", f"{mm['lung_height_mm'] / 10:.1f} cm",
         "Estimated apex-to-diaphragm height: 1.45 × the lungs' front-back size."),
        ("Both lungs", f"{mm['lung_volume_l']:.1f} L",
         "Estimated air-filled volume. A healthy adult holds about 4–6 L."),
        ("Right : left", f"{100 * right / total:.0f} : {100 * left / total:.0f}",
         "The right lung is normally a little bigger (about 55 : 45); a big difference "
         "can mean a collapsed or diseased part."),
    ], (1.45, 2.05, CONTENT_W - 3.5))

    writer.ensure(2.2)                     # keep the heading with its table
    writer.heading("What each part of the model comes from", 12.5, gap=0.1)
    rows = [(label.replace(" (illustrative)", ""), _COLOUR_NAMES.get(key, ""),
             "Your picture (steps 4–8)" if key in _FROM_PICTURE else
             "Your picture: the body outline, grown like the lungs" if key == "chest" else
             "Your picture: the dense spots of step 8, joined to an illustrative tree"
             if key == "arteries" else "Illustrative: normal anatomy fitted to your chest outline")
            for key, (_c, _o, label) in IMAGE_LAYERS.items()]
    writer.table(("Part", "Colour", "Source"), rows, (2.0, 1.75, CONTENT_W - 3.75))

    writer.callout("Important",
                   "The head-to-feet depth, the volumes and the illustrative organs are "
                   "estimates from a single slice. They help to picture where the tumour is "
                   "and what is near it, but they are not measurements. A doctor must confirm "
                   "size, position and stage on the full CT scan. Made for learning: this is "
                   "not a medical diagnosis.", face="#fef2f2", edge="#dc2626")


# ---------------------------------------------------------------- accuracy test
def _accuracy_charts(summary):
    """Left: the 2 x 2 table of answers. Right: tumours found, by size (with 95 % CI)."""
    figure = Figure(figsize=(7.4, 2.9), dpi=170, layout="constrained")
    figure.patch.set_facecolor("white")
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.25]})

    c = summary["confusion"]
    cells = [[c["tp"], c["fn"]], [c["fp"], c["tn"]]]
    good = [[True, False], [False, True]]
    for i in range(2):
        for j in range(2):
            face = "#dcfce7" if good[i][j] else "#fee2e2"
            edge = "#16a34a" if good[i][j] else "#dc2626"
            left.add_patch(FancyBboxPatch((j + 0.04, 1 - i + 0.04), 0.92, 0.92,
                                          boxstyle="round,pad=0,rounding_size=0.06",
                                          facecolor=face, edgecolor=edge, linewidth=1.2))
            word = [["correct alarm", "missed"], ["false alarm", "correct all-clear"]][i][j]
            left.text(j + 0.5, 1 - i + 0.58, str(cells[i][j]), ha="center", va="center",
                      fontsize=17, weight="bold", color=NAVY)
            left.text(j + 0.5, 1 - i + 0.25, word, ha="center", va="center", fontsize=7.5,
                      color=BODY)
    left.set_xlim(-0.75, 2.02)
    left.set_ylim(-0.02, 2.3)
    left.text(0.5, 2.12, "said\nABNORMAL", ha="center", va="center", fontsize=7.2, color=MUTED,
              weight="bold")
    left.text(1.5, 2.12, "said\nNORMAL", ha="center", va="center", fontsize=7.2, color=MUTED,
              weight="bold")
    left.text(-0.06, 1.5, "has\ntumour", ha="right", va="center", fontsize=7.2, color=MUTED,
              weight="bold")
    left.text(-0.06, 0.5, "no\ntumour", ha="right", va="center", fontsize=7.2, color=MUTED,
              weight="bold")
    left.set_title("What the program answered", fontsize=9, color=NAVY, loc="left")
    left.axis("off")

    bands = [b for b in summary["by_size"] if b["total"]]
    names = [b["band"].replace(" (", "\n(") for b in bands]
    values = [b["value"] or 0 for b in bands]
    low = [v - b["ci95"][0] for v, b in zip(values, bands)]
    high = [b["ci95"][1] - v for v, b in zip(values, bands)]
    x = np.arange(len(bands))
    right.bar(x, values, width=0.55, color=ACCENT, zorder=2)
    right.errorbar(x, values, yerr=[low, high], fmt="none", ecolor=NAVY, elinewidth=1,
                   capsize=4, zorder=3)
    for xi, value, band in zip(x, values, bands):
        right.text(xi + 0.3, value + 2, f"{value:.0f} %\n({band['hits']}/{band['total']})",
                   fontsize=7.2, color=INK, va="bottom")
    right.set_xticks(x, names, fontsize=7.2, color=BODY)
    right.set_ylim(0, 112)
    right.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100 %"], fontsize=7,
                     color=MUTED)
    right.grid(axis="y", color=LINE, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        right.spines[side].set_visible(False)
    right.spines["bottom"].set_color(LINE)
    right.tick_params(length=0)
    right.set_title("Tumours found at the right spot, by size", fontsize=9, color=NAVY,
                    loc="left")
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())


def _accuracy_examples(rows):
    """Four real test pictures: found, missed, false alarm, correct all-clear."""
    from matplotlib.lines import Line2D
    from src.evaluation.evaluate import SLICES, abnormal_mask, truth_mask
    from src.pipeline import analyse

    def pick(test):
        chosen = [r for r in rows if test(r)]
        chosen.sort(key=lambda r: -r["tumour_mm2"])
        return chosen[len(chosen) // 3] if chosen else None

    cases = [
        ("Found: tumour at the right spot",
         pick(lambda r: r["truth"] == 1 and r["verdict"] == 1 and r["right_spot"])),
        ("Missed: tumour called normal",
         pick(lambda r: r["truth"] == 1 and r["verdict"] != 1)),
        ("False alarm: no tumour, called abnormal",
         pick(lambda r: r["truth"] == 0 and r["verdict"] == 1)),
        ("Correct all-clear: no tumour, called normal",
         pick(lambda r: r["truth"] == 0 and r["verdict"] == 0)),
    ]
    cases = [(title, row) for title, row in cases if row is not None]
    figure = Figure(figsize=(7.4, 3.7 * ((len(cases) + 1) // 2) / 2 + 0.4), dpi=170,
                    layout="constrained")
    figure.patch.set_facecolor("white")
    FigureCanvasAgg(figure)
    for index, (title, row) in enumerate(cases):
        axes = figure.add_subplot((len(cases) + 1) // 2, 2, index + 1)
        if "flagged" in row:            # the regions the cross-validated SVM flagged
            from src.evaluation.train import candidates
            from src.pipeline import run_steps
            from src.steps import step1_load_image
            results = run_steps(step1_load_image.load(SLICES / row["file"]), last=7)
            found = np.zeros(results["BW1"].shape, bool)
            flagged = {int(k) for k in str(row["flagged"]).split(";") if k != ""}
            for k, (mask, (r0, c0)) in enumerate(candidates(results)):
                if k in flagged:
                    found[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]] |= mask
        else:
            results = analyse(SLICES / row["file"])
            found = abnormal_mask(results)
        axes.imshow(results["I"], cmap="gray", vmin=0, vmax=255)
        truth = truth_mask(row, results)
        if found.any():
            tint = np.zeros(found.shape + (4,))
            tint[..., :3] = (0.49, 0.23, 0.93)
            tint[..., 3] = found * 0.65
            axes.imshow(tint, interpolation="nearest")
        if truth.any():
            axes.contour(truth, levels=[0.5], colors=["#22c55e"], linewidths=1.3)
        axes.set_title(title, fontsize=8.2, color=NAVY, loc="left")
        axes.text(0.01, 0.02, f"{row['file']}", transform=axes.transAxes, fontsize=6,
                  color="white", va="bottom")
        axes.axis("off")
    figure.legend(handles=[Line2D([], [], color="#22c55e", lw=2, label="tumour drawn by experts"),
                           Line2D([], [], color="#7c3aed", lw=6, alpha=0.7,
                                  label="region the program called abnormal")],
                  loc="outside lower center", ncol=2, fontsize=7.5, frameon=False)
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())


def _accuracy_section(writer):
    import csv
    from src.evaluation.evaluate import RESULTS, load_summary

    summary = load_summary()
    if summary is None:
        return
    with open(RESULTS / "results.csv", newline="") as f:
        rows = [{**r, "truth": int(r["truth"]), "verdict": int(r["verdict"]),
                 "right_spot": int(r["right_spot"]), "tumour_mm2": float(r["tumour_mm2"])}
                for r in csv.DictReader(f)]

    baseline = load_summary("baseline_summary.json")
    trained = "method" in summary
    writer.new_page("Accuracy test")
    writer.heading("How accurate is the program?", 18, kicker="Accuracy test on real CT scans")
    writer.paragraph(
        f"The program was tested on {summary['pictures']} CT pictures of "
        f"{summary['patients']} lung-cancer patients from the Medical Segmentation Decathlon "
        f"(Task 06, Lung), where experts drew every tumour by hand. "
        f"{summary['tumour_pictures']} pictures cut through a tumour and "
        f"{summary['normal_pictures']} do not (they lie at least 3 cm away from it). Each "
        "picture was made like the sample: lung window, cropped to the body. The program's "
        "answer was compared with the experts' drawing.", 10, gap=0.12)
    if trained:
        writer.paragraph(
            f"The SVM of step 8 was trained on {summary['regions']:,} regions of these "
            "pictures. To keep the test fair, the patients were split into 5 groups: each "
            "group was judged by an SVM trained only on the other 20 patients (patient-wise "
            "cross-validation), so every number below is for patients the SVM had never "
            "seen. Its settings were also chosen inside the training patients only.",
            10, gap=0.15)

    def pct(key):
        value = summary[key]["value"]
        return "–" if value is None else f"{value:.0f} %"

    writer.tiles([
        ("Accuracy", pct("accuracy"), "answers that were right"),
        ("Sensitivity", pct("sensitivity"), "tumour pictures called abnormal"),
        ("Specificity", pct("specificity"), "normal pictures called normal"),
        ("Right spot", pct("right_spot"), "tumours found where they are"),
    ])
    writer.figure(_accuracy_charts(summary), "FIGURE A.1  ·  RESULTS",
                  "How to read it: green boxes are right answers, red boxes wrong ones. The "
                  "bars show how many tumours were found at the right spot for small, medium "
                  "and large tumour cross-sections; the black lines are 95 % confidence "
                  "intervals (with few pictures the true value can lie anywhere on the line).")

    def ci(key):
        r = summary[key]
        return f"{r['value']:.1f} %  ({r['ci95'][0]:.0f}–{r['ci95'][1]:.0f} %)" \
            if r["value"] is not None else "–"

    writer.heading("Every number, explained", 12.5, gap=0.1)
    c = summary["confusion"]
    writer.table(("Number", "Value (95 % CI)", "What it means"), [
        ("Accuracy", ci("accuracy"), "Share of all pictures that got the right answer."),
        ("Sensitivity", ci("sensitivity"),
         f"Of {summary['tumour_pictures']} pictures with a tumour, how many were called "
         "abnormal. Low sensitivity = tumours are missed: the most dangerous error."),
        ("Specificity", ci("specificity"),
         f"Of {summary['normal_pictures']} pictures without a tumour, how many were called "
         "normal. Low specificity = false alarms (worry, extra tests)."),
        ("Precision", ci("precision"), "When the program says abnormal, how often a tumour "
         "is really there."),
        ("F1 score", f"{summary['f1']:.1f} %", "One number that balances precision and "
         "sensitivity (100 % = perfect)."),
        ("Right spot", ci("right_spot"), "Tumour pictures where a region called abnormal "
         "really lies on the tumour. An alarm caused by something else does not count."),
        ("Dice (outline)", f"{summary['dice_mean']:.2f} mean, {summary['dice_median']:.2f} "
         "median" if summary["dice_mean"] is not None else "–",
         "For tumours found at the right spot: how well the found outline matches the "
         "experts' (1 = identical, 0 = no overlap)."),
        ("Counts", f"{c['tp']} found, {c['fn']} missed, {c['fp']} false alarms, "
         f"{c['tn']} all-clear", "The four boxes of figure A.1."),
    ], (1.45, 2.05, CONTENT_W - 3.5))

    if trained and baseline:
        writer.heading("Before and after training on real pictures", 12.5, gap=0.1)

        def both(key, note):
            b, t = baseline[key]["value"], summary[key]["value"]
            return (key.replace("_", " ").capitalize(), f"{b:.0f} %  →  {t:.0f} %", note)

        writer.table(("Number", "Before → after", "What changed"), [
            both("accuracy", "Right answers overall."),
            both("sensitivity", "Tumours caught: the most important number for a "
                 "screening tool."),
            both("specificity", "Tumour-free pictures called normal: more false alarms now, "
                 "the price of catching more tumours."),
            both("right_spot", "Tumours found exactly where the experts drew them."),
        ], (1.45, 2.05, CONTENT_W - 3.5))
        writer.paragraph(
            "Before: SVM trained on drawn (synthetic) shapes, three numbers per region, and "
            "a lung mask that left out tumours touching the chest wall. After: the lung mask "
            "takes back such tumours (step 7, rolling ball: 123 of 150 tumours inside the "
            "lungs instead of 68), specks too small to judge are skipped, and the SVM learns "
            "from real regions with six extra numbers (step 8).", 9, MUTED, gap=0.18)

    writer.figure(_accuracy_examples(rows), "FIGURE A.2  ·  EXAMPLES FROM THE TEST",
                  "How to read it: the green line is the tumour drawn by experts, the violet "
                  "colour what the program called abnormal. Real pictures from the test set.")

    writer.callout(
        "What this means",
        ("Trained on real pictures, the program now catches about 4 in 5 tumour slices and "
         "points at the right spot in 3 of 5. It still raises a false alarm on about 4 in "
         "10 tumour-free slices, mostly on large vessels near the lung root and on tissue "
         "at the lung's edge. It finds medium tumours best (about 7 in 10) and misses more "
         "of the small and the very large ones. The test is small "
         "(25 patients, all with lung cancer, one source), so the true values can be "
         "anywhere in the 95 % ranges. A doctor must always check the scan: this is a "
         "learning project, not a medical device.") if trained else
        ("These numbers come from real patients, so they show how far the method of this "
         "assignment can be trusted. The SVM of step 8 was trained on drawn (synthetic) "
         "shapes, not on real scans, and it only sees three numbers per region (area, "
         "perimeter, eccentricity). Made for learning: this program is not a medical "
         "device."), face="#fffbeb", edge="#d97706")


def _glossary(writer):
    writer.new_page("Glossary")
    writer.heading("Glossary", 18, kicker="Words used in this report")
    writer.paragraph("The technical words of this report in plain English.", 10, MUTED,
                     gap=0.15)
    writer.table(("Word", "Meaning"), GLOSSARY, (1.95, CONTENT_W - 1.95), sizes=(8.8, 8.8))


def write_report(path, results, params_by_step=None, on_page=None):
    """Write the PDF. results must hold every step's results (run them first).

    params_by_step: {step number: settings}; on_page(done, total) reports progress
    once per section. Returns the number of pages.
    """
    params_by_step = params_by_step or {}
    writer = ReportWriter(results.get("file_name", "image"))
    steps = [step for step in STEPS if step["module"]]
    sections = 5 + len(steps)

    def progress(done):
        if on_page:
            on_page(done, sections)

    _cover(writer, results)
    progress(1)
    _summary(writer, results)
    progress(2)
    for index, step in enumerate(steps, start=3):
        params = {**default_params(step["module"]), **params_by_step.get(step["number"], {})}
        _step_section(writer, step, results, params)
        progress(index)
    _model3d_section(writer, results)
    progress(sections - 2)
    _accuracy_section(writer)
    progress(sections - 1)
    _glossary(writer)
    progress(sections)
    return writer.finish(path, f"Lung CT analysis - {writer.file_name}")
