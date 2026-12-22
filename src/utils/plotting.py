"""Shared matplotlib drawing helpers, so every step's figure looks the same.

Chart style follows the dataviz rules used in this project:
- one series -> one colour, no legend (the title says what is plotted)
- thin 2px line with a light wash under it instead of heavy solid bars
- hairline solid gridlines, no chart borders
- a dashed reference line (mean) that carries its name and number
- only the important points are labelled (the two peaks); the hover
  tooltip in the app gives every other value
- text always uses the text colours, never the data colour
"""

import matplotlib
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

matplotlib.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
matplotlib.rcParams["axes.titleweight"] = "bold"

SERIES = "#257de0"   # data colour (blue)
BEFORE = "#94a3b8"   # the 'before' series in a comparison (quiet gray)
TEXT = "#0f172a"     # primary text
MUTED = "#64748b"    # secondary text, reference lines
GRID = "#e5e9f0"     # hairline grid


def show_gray(axes, image, title=""):
    """Grayscale image like MATLAB imshow (0 = black, 255 = white)."""
    axes.imshow(image, cmap="gray", vmin=0, vmax=255)
    axes.set_title(title, fontsize=11, color=TEXT, pad=8)
    axes.axis("off")


def show_binary(axes, mask, title=""):
    """Binary image like MATLAB imshow(BW): 0 = black, 1 = white."""
    axes.imshow(mask.astype(np.uint8), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes.set_title(title, fontsize=11, color=TEXT, pad=8)
    axes.axis("off")
    axes.hover_label = "BW (1 = white)"


def show_overlay(axes, image, mask, title=""):
    """Grayscale image with the white part of a mask tinted in the series colour."""
    axes.imshow(image, cmap="gray", vmin=0, vmax=255)
    tint = np.zeros(mask.shape + (4,))
    tint[..., :3] = matplotlib.colors.to_rgb(SERIES)
    tint[..., 3] = mask * 0.45
    axes.imshow(tint, interpolation="nearest")
    axes.set_title(title, fontsize=11, color=TEXT, pad=8)
    axes.axis("off")


def show_region_measure(axes, image, features, margin=18, title=""):
    """Zoom on one region: its traced boundary (perimeter) and the ellipse with the
    same second moments (eccentricity), with the major and minor axes."""
    from matplotlib.patches import Ellipse
    boundary = features["boundary"]
    top, left = boundary.min(axis=0) - margin
    bottom, right = boundary.max(axis=0) + margin
    axes.imshow(image, cmap="gray", vmin=0, vmax=255)
    axes.set_xlim(max(left, -0.5), min(right, image.shape[1] - 0.5))
    axes.set_ylim(min(bottom, image.shape[0] - 0.5), max(top, -0.5))
    axes.plot(boundary[:, 1], boundary[:, 0], color=SERIES, linewidth=2, label="Boundary (perimeter)")

    (x, y), major, minor, angle = (features["centroid"], features["major"],
                                   features["minor"], features["orientation"])
    axes.add_patch(Ellipse((x, y), major, minor, angle=-angle, fill=False, color="white",
                           linewidth=1.3, linestyle=(0, (4, 3))))
    radians = np.radians(angle)          # MATLAB angle: counter-clockwise, y axis up
    major_dir = (np.cos(radians), -np.sin(radians))
    minor_dir = (np.sin(radians), np.cos(radians))
    for length, (ux, uy), style in ((major, major_dir, "-"), (minor, minor_dir, ":")):
        dx, dy = ux * length / 2, uy * length / 2
        axes.plot([x - dx, x + dx], [y - dy, y + dy], color="white", linewidth=1.1,
                  linestyle=style)
    axes.plot(x, y, "o", markersize=5, markerfacecolor="white", markeredgecolor=SERIES)
    axes.set_title(title, fontsize=11, color=TEXT, pad=8)
    axes.axis("off")


def show_classified_regions(axes, image, regions, title=""):
    """Image with every candidate region outlined: abnormal in blue (thick), normal in gray."""
    axes.imshow(image, cmap="gray", vmin=0, vmax=255)
    for features, label in sorted(regions, key=lambda item: item[1]):
        boundary = features["boundary"]
        axes.plot(boundary[:, 1], boundary[:, 0], color=SERIES if label else "#e2e8f0",
                  linewidth=2.2 if label else 1.0, zorder=3 if label else 2)
    axes.set_title(title, fontsize=11, color=TEXT, pad=8)
    axes.axis("off")


def draw_feature_scatter(axes, training, labels, regions, lung_area, title=""):
    """Training shapes (area vs eccentricity) by class, with this image's regions on top.

    training : list of feature dicts, labels : 0 normal / 1 abnormal
    regions  : [(feature dict, predicted label)] measured on the image
    Area is shown as % of the lung area (training shapes: of the reference lungs),
    the same scale the SVM uses.
    """
    from src.config import REFERENCE_LUNG_AREA
    areas = np.array([sample["area"] for sample in training]) / REFERENCE_LUNG_AREA * 100
    eccs = np.array([sample["eccentricity"] for sample in training])
    for label, color, name in ((0, BEFORE, "Training: normal (synthetic)"),
                               (1, SERIES, "Training: abnormal (synthetic)")):
        pick = labels == label
        axes.scatter(areas[pick], eccs[pick], s=34, color=color, alpha=0.75,
                     edgecolors="white", linewidths=1.2, label=name, zorder=2)

    # legend key in neutral colours: the fill of each diamond is its predicted class
    axes.scatter([], [], s=40, marker="D", color="white", edgecolors=TEXT, linewidths=1.4,
                 label="This image's regions (fill = SVM result)")
    for features, label in regions:
        share = features["area"] / max(lung_area, 1) * 100
        axes.scatter(share, features["eccentricity"], s=70 if label else 40,
                     marker="D", color=SERIES if label else BEFORE, edgecolors=TEXT,
                     linewidths=1.4, zorder=4)
        if label:
            axes.annotate(f"Abnormal region\narea {features['area']:,}, ecc {features['eccentricity']:.2f}",
                          xy=(share, features["eccentricity"]), xytext=(-30, -70),
                          textcoords="offset points", ha="right", va="top", fontsize=8,
                          color=TEXT, zorder=5,
                          arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
                          bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, lw=0.8))

    axes.set_xscale("log")
    axes.set_ylim(-0.03, 1.05)
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}%"))
    axes.set_xlabel("Area (% of lung area, log scale)", fontsize=9, color=MUTED)
    axes.set_ylabel("Eccentricity", fontsize=9, color=MUTED)
    axes.tick_params(colors=MUTED, labelsize=8, length=0)
    axes.grid(color=GRID, linewidth=0.75)
    axes.set_axisbelow(True)
    for spine in axes.spines.values():
        spine.set_visible(False)
    legend = axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
                         fontsize=8, handletextpad=0.3, borderaxespad=0.1, columnspacing=1.2)
    for text in legend.get_texts():
        text.set_color(TEXT)
    axes.set_title(title, fontsize=11, color=TEXT, pad=40)


def draw_real_scatter(axes, X, y, regions, lung_area, title=""):
    """Real CT training regions (area vs thickness, the two strongest numbers) by
    class, with this image's judged regions on top as diamonds.

    X: rows of classifier.real_vector (log area share at 0, log thickness at 5)
    """
    areas = np.exp(X[:, 0]) * 100
    thick = np.exp(X[:, 5]) - 1e-3
    for label, color, name, size in ((0, BEFORE, "Training: normal (real CT)", 18),
                                     (1, SERIES, "Training: tumour (real CT)", 26)):
        pick = y == label
        axes.scatter(areas[pick], thick[pick], s=size, color=color, alpha=0.55,
                     edgecolors="white", linewidths=0.6, label=name, zorder=2 + label)
    axes.scatter([], [], s=40, marker="D", color="white", edgecolors=TEXT, linewidths=1.4,
                 label="This image's regions (fill = SVM result)")
    for features, label in regions:
        if "thickness" not in features:          # specks too small to judge
            continue
        share = features["area"] / max(lung_area, 1) * 100
        axes.scatter(share, features["thickness"], s=70 if label else 40, marker="D",
                     color=SERIES if label else BEFORE, edgecolors=TEXT, linewidths=1.4,
                     zorder=5)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}%"))
    axes.set_xlabel("Area (% of lung area, log scale)", fontsize=9, color=MUTED)
    axes.set_ylabel("Thickness (relative, log scale)", fontsize=9, color=MUTED)
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    def some(unit=""):          # label 2 and 5 between the powers of ten
        def label(value, _pos):
            lead = round(value / 10 ** np.floor(np.log10(value)))
            return f"{value:g}{unit}" if lead in (2, 5) else ""
        return FuncFormatter(label)
    axes.yaxis.set_minor_formatter(some())
    axes.xaxis.set_minor_formatter(some("%"))
    axes.tick_params(which="both", colors=MUTED, labelsize=8, length=0)
    axes.grid(color=GRID, linewidth=0.75)
    axes.set_axisbelow(True)
    for spine in axes.spines.values():
        spine.set_visible(False)
    legend = axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
                         fontsize=8, handletextpad=0.3, borderaxespad=0.1, columnspacing=1.2)
    for text in legend.get_texts():
        text.set_color(TEXT)
    axes.set_title(title, fontsize=11, color=TEXT, pad=40)


def show_magnitude(figure, axes, values, title="", label="", hover_label="change"):
    """Map of non-negative values (e.g. a difference image).

    Sequential single-hue scale: white = 0 (no change), dark blue = large.
    The top of the scale is the 99.5th percentile so a few extreme pixels
    don't wash out everything else.
    """
    top = max(float(np.percentile(values, 99.5)), 1.0)
    picture = axes.imshow(values, cmap="Blues", vmin=0, vmax=top)
    axes.set_title(title, fontsize=11, color=TEXT, pad=8)
    axes.axis("off")
    bar = figure.colorbar(picture, ax=axes, fraction=0.046, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    bar.set_label(label, fontsize=9, color=MUTED)
    axes.hover_label = hover_label  # word used by the app's hover tooltip


def draw_transfer_curve(axes, lut, title="", mark_level=None):
    """Input -> output mapping of a point operation (e.g. gamma), 0-255 on both axes.

    lut        : output level for every input level
    mark_level : one input level to label, e.g. 64 -> "64 → 128"
    """
    levels = np.arange(256)
    axes.plot(levels, levels, color=MUTED, linewidth=1.1, linestyle=(0, (4, 3)))
    axes.text(232, 214, "No change", color=MUTED, fontsize=8, rotation=45,
              ha="center", va="center", rotation_mode="anchor",
              bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    axes.plot(levels, lut, color=SERIES, linewidth=2, solid_capstyle="round")

    if mark_level is not None:
        out = int(lut[mark_level])
        axes.plot([mark_level, mark_level], [0, out], color=GRID, linewidth=1)
        axes.plot([0, mark_level], [out, out], color=GRID, linewidth=1)
        axes.plot(mark_level, out, "o", markersize=6.5, markerfacecolor=SERIES,
                  markeredgecolor="white", markeredgewidth=1.5, zorder=5)
        axes.annotate(f"{mark_level} → {out}", xy=(mark_level, out), xytext=(10, -4),
                      textcoords="offset points", fontsize=8, color=TEXT, va="top",
                      bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, lw=0.8))

    axes.set_xlim(0, 255)
    axes.set_ylim(0, 255)
    axes.set_aspect("equal")
    axes.set_xticks([0, 64, 128, 192, 255])
    axes.set_yticks([0, 64, 128, 192, 255])
    axes.set_title(title, fontsize=11, color=TEXT, pad=8)
    axes.set_xlabel("Input level (J)", fontsize=9, color=MUTED)
    axes.set_ylabel("Output level (K)", fontsize=9, color=MUTED)
    axes.tick_params(colors=MUTED, labelsize=8, length=0)
    axes.grid(color=GRID, linewidth=0.75)
    axes.set_axisbelow(True)
    for spine in axes.spines.values():
        spine.set_visible(False)

    # hover: crosshair on the curve, "input → output" tooltip
    axes.hover_counts = lut
    axes.hover_template = ("→ {value}", "Input level {level}")


def draw_histogram(figure, spec, counts, title="", peaks=(), mean=None):
    """Draw a 256-bin histogram like MATLAB imhist, with a gray-level strip below.

    spec  : a gridspec cell to draw into
    peaks : list of (gray_level, label) to mark on the plot
    mean  : optional mean gray level, drawn as a dashed reference line
    """
    top = counts.max() * 1.24
    axes = _histogram_frame(figure, spec, top, title)

    # the data: line + light wash
    levels = np.arange(256)
    axes.fill_between(levels, counts, step="mid", color=SERIES, alpha=0.14, linewidth=0)
    axes.step(levels, counts, where="mid", color=SERIES, linewidth=1.5)

    # reference line: mean
    if mean is not None:
        axes.axvline(mean, color=MUTED, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)
        # written along the line, in the empty valley, so it never hits a peak label
        axes.text(mean + 2, top * 0.55, f"Mean {mean:.1f}", color=MUTED, fontsize=8,
                  rotation=90, va="center", ha="left",
                  bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))

    # direct labels on the peaks only
    for level, label in peaks:
        axes.plot(level, counts[level], "o", markersize=6.5, markerfacecolor=SERIES,
                  markeredgecolor="white", markeredgewidth=1.5, zorder=5)
        axes.annotate(
            f"{label}\nlevel {level}", xy=(level, counts[level]),
            xytext=(0, 14), textcoords="offset points", ha="center",
            fontsize=8, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, lw=0.8),
        )

    axes.hover_counts = counts  # lets the app show a crosshair + tooltip on hover
    return axes


def draw_histogram_comparison(figure, spec, series, title=""):
    """Two histograms on one chart: [("Original (I)", counts), ("Enhanced (K)", counts)].

    The first (the 'before') is a quiet gray line; the last (the result) is the
    blue line with its wash. Two series -> a legend with line keys.
    """
    top = max(counts.max() for _name, counts in series) * 1.15
    axes = _histogram_frame(figure, spec, top, title)
    levels = np.arange(256)

    hover = []
    for index, (name, counts) in enumerate(series):
        is_result = index == len(series) - 1
        color = SERIES if is_result else BEFORE
        if is_result:
            axes.fill_between(levels, counts, step="mid", color=SERIES, alpha=0.14, linewidth=0)
        axes.step(levels, counts, where="mid", color=color, linewidth=1.5, label=name,
                  zorder=3 if is_result else 2)
        hover.append((name, color, counts))

    # legend between the title and the plot, so it never sits on the data
    legend = axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(series),
                         frameon=False, fontsize=8, handlelength=1.6, borderaxespad=0.1)
    axes.set_title(title, fontsize=11, color=TEXT, pad=22)
    for text in legend.get_texts():
        text.set_color(TEXT)

    axes.hover_counts = series[-1][1]   # the dot follows the result line
    axes.hover_series = hover           # the tooltip lists every series
    return axes


def draw_threshold_histogram(figure, spec, counts, threshold, names, title=""):
    """Histogram split at a threshold: levels at or below it in gray, above it in blue.

    threshold : gray level (pixels above it become white)
    names     : (name of the dark class, name of the bright class) for the legend
    """
    top = counts.max() * 1.15
    axes = _histogram_frame(figure, spec, top, title)
    levels = np.arange(256)
    dark = levels <= threshold
    for part, color, name in ((dark, BEFORE, names[0]), (~dark, SERIES, names[1])):
        # each class only over its own levels (NaN breaks the line elsewhere)
        values = np.where(part, counts, np.nan)
        axes.fill_between(levels, np.nan_to_num(values), where=part, step="mid", color=color,
                          alpha=0.18, linewidth=0)
        axes.step(levels, values, where="mid", color=color, linewidth=1.5, label=name)

    axes.axvline(threshold + 0.5, color=TEXT, linewidth=1.1, linestyle=(0, (4, 3)), zorder=4)
    axes.text(threshold + 3, top * 0.97, f"Otsu threshold {threshold:g}", color=TEXT,
              fontsize=8, rotation=90, va="top", ha="left",
              bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=5)

    legend = axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                         frameon=False, fontsize=8, handlelength=1.6, borderaxespad=0.1)
    axes.set_title(title, fontsize=11, color=TEXT, pad=22)
    for text in legend.get_texts():
        text.set_color(TEXT)
    axes.hover_counts = counts
    return axes


def draw_cumulative(figure, spec, series, title=""):
    """Cumulative histograms (CDF, % of pixels at or below each level).

    series: [("Before (J)", counts), ("Enhanced (K)", counts)]. A perfectly flat
    (evenly spread) histogram gives a straight diagonal; that line is drawn as a
    dashed reference, so the closer a curve hugs it, the more even the histogram.
    """
    axes = _histogram_frame(figure, spec, 100, title)
    axes.set_ylim(0, 104)
    axes.set_ylabel("Pixels at or below level (%)", fontsize=9, color=MUTED)
    axes.yaxis.set_major_locator(MaxNLocator(5))
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:.0f}%"))
    levels = np.arange(256)

    # reference: a perfectly flat histogram gives this straight diagonal.
    # Named in the legend, since a label on the line would collide with the curves.
    axes.plot([-0.5, 255.5], [0, 100], color=MUTED, linewidth=1.1, linestyle=(0, (4, 3)),
              zorder=1, label="Perfectly even")

    hover = []
    for index, (name, counts) in enumerate(series):
        is_result = index == len(series) - 1
        color = SERIES if is_result else BEFORE
        cdf = np.cumsum(counts) / counts.sum() * 100
        axes.step(levels, cdf, where="post", color=color, linewidth=2 if is_result else 1.5,
                  label=name, zorder=3 if is_result else 2)
        hover.append((name, color, cdf))

    legend = axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(series) + 1,
                         frameon=False, fontsize=8, handlelength=1.6, borderaxespad=0.1)
    axes.set_title(title, fontsize=11, color=TEXT, pad=22)
    for text in legend.get_texts():
        text.set_color(TEXT)

    axes.hover_counts = hover[-1][2]
    axes.hover_series = hover
    axes.hover_series_format = "{:.1f} %"
    return axes


def _histogram_frame(figure, spec, top, title):
    """Empty histogram axes (0-255, hairline grid) with the gray-level strip below."""
    cell = spec.subgridspec(2, 1, height_ratios=[16, 1], hspace=0.0)
    axes = figure.add_subplot(cell[0])
    strip = figure.add_subplot(cell[1], sharex=axes)

    axes.set_xlim(-0.5, 255.5)
    axes.set_ylim(0, top)
    axes.set_title(title, fontsize=11, color=TEXT, pad=8)
    axes.set_ylabel("Number of pixels", fontsize=9, color=MUTED)
    axes.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:,.0f}"))
    axes.tick_params(labelbottom=False, bottom=False, left=False, colors=MUTED, labelsize=8)
    axes.grid(axis="y", color=GRID, linewidth=0.75)
    axes.set_axisbelow(True)
    for spine in axes.spines.values():
        spine.set_visible(False)

    # gray-level strip under the x axis, like MATLAB imhist
    strip.imshow(np.arange(256)[None, :], cmap="gray", aspect="auto",
                 extent=(-0.5, 255.5, 0, 1))
    strip.set_yticks([])
    strip.set_xticks([0, 50, 100, 150, 200, 255])
    strip.tick_params(colors=MUTED, labelsize=8, length=0, pad=5)
    strip.set_xlabel("Gray level", fontsize=9, color=MUTED)
    for spine in strip.spines.values():
        spine.set_color(GRID)
    return axes
