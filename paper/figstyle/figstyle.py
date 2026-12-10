#!/usr/bin/env python3
"""House style for paper figures: Book Antiqua, purple main theme with contrast colours, Title Case labels.

Follows the conventions of figures4papers (Chen Liu,
CC BY-NC 4.0): minimalist spines, frameless legends, semantic colour roles, vector export. This module adds
the house palette and font, the Title Case pass, column-width figure sizes, MedAI chart types (paired delta,
calibration, ROC/PR, radar, per-run dots) and a colour check.

Import it from a plotting script:
    import sys; sys.path.insert(0, "<folder of this file>"); import figstyle as fs
    fs.apply_house_style(); fig, ax = fs.subplots(width="column")
    fs.make_grouped_bar(ax, ...); fs.finalize(fig, "figures/fig_main")
Or run it:  py -3 figstyle.py palette [--out swatch.png]   |   py -3 figstyle.py demo <outdir>
"""
import argparse
import math
import os
import re
import warnings

import matplotlib

if not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

# ---------------------------------------------------------------- palette

PALETTE = {
    "main": "#5B2A86",      # purple: the proposed method, the key result
    "deep": "#2E1A47",      # dark purple: text accents, the strongest tone of the sequential map
    "lilac": "#B59CD9",     # light purple: fills, bands, the ablated variants of ours
    "teal": "#1B998B",      # improvements, the second series
    "amber": "#F2A900",     # highlight, the one callout
    "coral": "#D1495B",     # contrast, failure cases, the baseline that loses
    "slate": "#6C8EBF",     # steel blue: the strong baseline (dE 31 from main under deuteranopia, L* 58 vs 28)
    "neutral": "#B8B8B8",   # other baselines, reference lines
    "ink": "#222222",       # text and axes
    "paper": "#FFFFFF",
}
# Who gets which colour. The same role keeps the same colour in every figure of a paper.
ROLES = {
    "ours": PALETTE["main"],
    "ours_variant": PALETTE["lilac"],
    "baseline": PALETTE["slate"],
    "other": PALETTE["neutral"],
    "improvement": PALETTE["teal"],
    "contrast": PALETTE["coral"],
    "highlight": PALETTE["amber"],
}
# Order of series when a plot has several and no roles are given: purple first, then the contrast set.
SERIES_NAMES = ("main", "teal", "amber", "coral", "slate", "deep", "neutral")
SERIES = [PALETTE[k] for k in SERIES_NAMES]

SEQ_CMAP = LinearSegmentedColormap.from_list("house_seq", ["#FFFFFF", PALETTE["lilac"], PALETTE["main"], PALETTE["deep"]])
DIV_CMAP = LinearSegmentedColormap.from_list("house_div", [PALETTE["amber"], "#FFFFFF", PALETTE["main"]])
for _cm in (SEQ_CMAP, DIV_CMAP):
    try:
        matplotlib.colormaps.register(_cm)
    except ValueError:
        pass

# ---------------------------------------------------------------- fonts and sizes

FONT_STACK = ["Book Antiqua", "Palatino Linotype", "Palatino", "TeX Gyre Pagella", "serif"]
# CVPR/ICCV (cvpr.sty, letter, two columns): column 3.25 in, text width 6.875 in. ECCV (LNCS): 4.8 in single column.
WIDTHS = {"column": 3.25, "text": 6.875, "half": 1.6, "lncs": 4.8}


def installed_font():
    """The first font of FONT_STACK that matplotlib can see, or None."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    for n in FONT_STACK[:-1]:
        if n in names:
            return n
    return None


def apply_house_style(font_size=8.0, context="paper"):
    """Set rcParams once before plotting. `font_size` is the body size of the figure text; the caption in
    cvpr.sty is 9 pt, so 8 pt labels at column width read at about the size of the caption.
    `context="slide"` scales everything up."""
    font = installed_font()
    if font is None:
        warnings.warn("Book Antiqua and Palatino are not installed; falling back to the default serif font")
    scale = 1.0 if context == "paper" else 1.6
    fs = font_size * scale
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": FONT_STACK,
        "font.size": fs,
        "axes.titlesize": fs,
        "axes.labelsize": fs,
        "xtick.labelsize": fs * 0.9,
        "ytick.labelsize": fs * 0.9,
        "legend.fontsize": fs * 0.9,
        "figure.titlesize": fs,
        "mathtext.fontset": "custom",
        "mathtext.rm": font or "serif",
        "mathtext.it": f"{font}:italic" if font else "serif:italic",
        "mathtext.bf": f"{font}:bold" if font else "serif:bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8 * scale,
        "axes.edgecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.major.width": 0.8 * scale,
        "ytick.major.width": 0.8 * scale,
        "xtick.major.size": 3 * scale,
        "ytick.major.size": 3 * scale,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "axes.grid": False,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "lines.linewidth": 1.4 * scale,
        "lines.markersize": 4 * scale,
        "patch.linewidth": 0.6 * scale,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,     # TrueType, so the PDF embeds Book Antiqua as text, not Type 3 outlines
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.color": PALETTE["ink"],
    })
    return font


def subplots(nrows=1, ncols=1, width="column", aspect=0.62, height=None, **kw):
    """Figure at a paper width. `width`: a key of WIDTHS or inches; `aspect` is height over width per panel."""
    w = WIDTHS[width] if isinstance(width, str) else float(width)
    h = height if height is not None else (w / ncols) * aspect * nrows
    return plt.subplots(nrows, ncols, figsize=(w, h), **kw)


# ---------------------------------------------------------------- Title Case

SMALL_WORDS = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "of", "on", "or", "per", "the", "to",
               "vs", "vs.", "with", "via", "from", "into", "over", "under", "without"}
_MATH = re.compile(r"(\$[^$]*\$)")
_LEAD = re.compile(r"^[\(\[\"'“]*")
_TRAIL = re.compile(r"[\)\]\"'”:;,.!?]*$")


def title_case(s):
    """Uppercase the first letter of each word, keep small words lower (except first and last), keep acronyms,
    units, numbers, LaTeX macros and math untouched. 'dice score (%) of the proposed method' ->
    'Dice Score (%) of the Proposed Method'."""
    if not isinstance(s, str) or not s.strip():
        return s
    parts = _MATH.split(s)
    out = []
    for pi, part in enumerate(parts):
        if pi % 2 == 1:  # math span
            out.append(part)
            continue
        tokens = re.split(r"(\s+)", part)
        word_idx = [i for i, t in enumerate(tokens) if t and not t.isspace()]
        for k, ti in enumerate(word_idx):
            t = tokens[ti]
            lead = _LEAD.match(t).group(0)
            trail = _TRAIL.search(t).group(0)
            body = t[len(lead):len(t) - len(trail)] if trail else t[len(lead):]
            if not body:
                continue
            prev = tokens[word_idx[k - 1]] if k else ""
            if body.isupper() or any(ch.isdigit() for ch in body) or "/" in body or body.startswith("\\") \
                    or any(ch.isupper() for ch in body[1:]):
                new = body  # acronym, number, unit, LaTeX macro, or a product name such as nnU-Net or iPhone
            elif body.lower() in SMALL_WORDS and 0 < k < len(word_idx) - 1 and not prev.endswith((":", ".")):
                new = body.lower()
            else:
                new = "-".join(h[:1].upper() + h[1:] for h in body.split("-"))
            tokens[ti] = lead + new + trail
        out.append("".join(tokens))
    return "".join(out)


def apply_title_case(ax):
    """Title Case the axis labels, title, legend entries and categorical tick labels of one Axes.
    Free annotations (ax.text) are the author's wording and are left alone."""
    ax.set_xlabel(title_case(ax.get_xlabel()))
    ax.set_ylabel(title_case(ax.get_ylabel()))
    ax.set_title(title_case(ax.get_title()))
    leg = ax.get_legend()
    if leg is not None:
        for t in leg.get_texts():
            t.set_text(title_case(t.get_text()))
    for axis, get_lim, set_lim in ((ax.xaxis, ax.get_xlim, ax.set_xlim), (ax.yaxis, ax.get_ylim, ax.set_ylim)):
        labels = [t.get_text() for t in axis.get_ticklabels()]
        # numeric ticks of log axes are mathtext ("$\mathdefault{10^{-3}}$"): words only count outside $...$
        words = [_MATH.sub("", lab) for lab in labels]
        if labels and any(re.search(r"[A-Za-z]{2,}", w) for w in words):
            lim = get_lim()
            try:
                axis.set_ticks(axis.get_ticklocs())
                axis.set_ticklabels([title_case(lab) for lab in labels])
            except Exception:
                pass
            set_lim(lim)  # set_ticks widens the view to ticks outside it; keep the author's limits


# ---------------------------------------------------------------- helpers

def _colors(n, colors=None, roles=None):
    if roles:
        return [ROLES[r] for r in roles]
    if colors:
        return list(colors)
    return [SERIES[i % len(SERIES)] for i in range(n)]


def make_grouped_bar(ax, categories, series, labels, colors=None, roles=None, ylabel=None, annotate=False,
                     fmt="{:.1f}", errors=None, ylim=None, width=0.8, edge=True):
    """Grouped bars: one group per category, one bar per series. `errors`: same shape as `series`, drawn as
    thin error bars (say what they are in the caption). Bars start at zero; crop the axis only with a reason."""
    series = [np.asarray(s, dtype=float) for s in series]
    n = len(series)
    if any(len(s) != len(categories) for s in series):
        raise ValueError("every series needs one value per category")
    cols = _colors(n, colors, roles)
    x = np.arange(len(categories))
    bw = width / n
    last = None
    for i, (s, lab) in enumerate(zip(series, labels)):
        pos = x - width / 2 + bw * (i + 0.5)
        err = None if errors is None else np.asarray(errors[i], dtype=float)
        last = ax.bar(pos, s, bw * 0.92, label=lab, color=cols[i], yerr=err, capsize=2 if err is not None else 0,
                      error_kw={"elinewidth": 0.7, "ecolor": PALETTE["ink"]},
                      edgecolor=PALETTE["ink"] if edge else "none", linewidth=0.4 if edge else 0)
        if annotate:
            tops = s if err is None else s + err
            for xi, v, top in zip(pos, s, tops):
                ax.annotate(fmt.format(v), (xi, top), xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", fontsize=plt.rcParams["font.size"] * 0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(list(categories))
    if ylabel:
        ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend()
    return last


def make_trend(ax, x, y_series, labels, colors=None, roles=None, bands=None, xlabel=None, ylabel=None,
               markers=True, band_alpha=0.18):
    """Lines over x. `bands`: list of (lo, hi) per series, filled with the line's colour (state in the caption
    whether it is a standard deviation or an interval). Markers help greyscale readers tell lines apart."""
    x = np.asarray(x, dtype=float)
    cols = _colors(len(y_series), colors, roles)
    mk = ["o", "s", "^", "D", "v", "P", "X"]
    for i, (y, lab) in enumerate(zip(y_series, labels)):
        y = np.asarray(y, dtype=float)
        if len(y) != len(x):
            raise ValueError("every series needs one value per x")
        ax.plot(x, y, label=lab, color=cols[i], marker=mk[i % len(mk)] if markers else None,
                markevery=max(1, len(x) // 8))
        if bands is not None and bands[i] is not None:
            lo, hi = bands[i]
            ax.fill_between(x, np.asarray(lo, float), np.asarray(hi, float), color=cols[i], alpha=band_alpha, linewidth=0)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.legend()


def make_heatmap(ax, matrix, x_labels=None, y_labels=None, cmap="house_seq", annotate=False, fmt="{:.2f}",
                 cbar_label=None, vmin=None, vmax=None, center=None):
    """Heatmap in the house sequential map, or the diverging map when `center` is given. Cell text flips
    to white on dark cells."""
    m = np.asarray(matrix, dtype=float)
    if center is not None:
        cmap = "house_div"
        span = float(np.nanmax(np.abs(m - center)))
        vmin, vmax = center - span, center + span
    # pcolormesh keeps the cells as vector rectangles; imshow would embed a raster image in the PDF
    im = ax.pcolormesh(m, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="white", linewidth=0.4, rasterized=False)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(m.shape[1]) + 0.5)
    ax.set_yticks(np.arange(m.shape[0]) + 0.5)
    if x_labels is not None:
        ax.set_xticklabels(x_labels, rotation=30, ha="right")
    else:
        ax.set_xticklabels([])
    if y_labels is not None:
        ax.set_yticklabels(y_labels)
    else:
        ax.set_yticklabels([])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    if annotate:
        lo, hi = im.norm.vmin, im.norm.vmax
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                if np.isnan(v):
                    continue
                if center is None:
                    dark = (v - lo) / (hi - lo + 1e-12) > 0.6
                else:
                    dark = (v - center) / ((hi - lo) / 2 + 1e-12) > 0.6
                ax.text(j + 0.5, i + 0.5, fmt.format(v), ha="center", va="center",
                        color="white" if dark else PALETTE["ink"], fontsize=plt.rcParams["font.size"] * 0.8)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    try:
        cb.solids.set_rasterized(False)
    except Exception:
        pass
    if cbar_label:
        cb.set_label(cbar_label)
    return im


def make_radar(ax, categories, series, labels, colors=None, roles=None, rmin=None, rmax=None, fill_alpha=0.12):
    """Radar over metrics or datasets; `ax` must be polar (`subplot_kw={"projection": "polar"}`). Keep the
    series count at 2 to 4 and put all series on one scale, or normalise and say so in the caption."""
    k = len(categories)
    ang = np.linspace(0, 2 * np.pi, k, endpoint=False).tolist()
    ang += ang[:1]
    cols = _colors(len(series), colors, roles)
    for i, (s, lab) in enumerate(zip(series, labels)):
        v = [float(t) for t in s] + [float(s[0])]
        ax.plot(ang, v, color=cols[i], label=lab, marker="o")
        ax.fill(ang, v, color=cols[i], alpha=fill_alpha)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(categories)
    if rmin is not None or rmax is not None:
        ax.set_ylim(rmin, rmax)
    ax.spines["polar"].set_color(PALETTE["neutral"])
    ax.grid(color=PALETTE["neutral"], linewidth=0.5, alpha=0.7)
    ax.set_rlabel_position(90 / k)
    ax.legend(loc="lower right", bbox_to_anchor=(1.25, -0.1))


def make_paired_delta(ax, names, before, after, labels=("Baseline", "Ours"), roles=("baseline", "ours"),
                      xlabel=None, annotate=True, fmt="{:+.1f}"):
    """Dumbbell plot: per dataset (or subgroup) the baseline value and ours, joined by a line, the gain written
    at the end. The MedAI staple for "better on every cohort"."""
    before = np.asarray(before, float)
    after = np.asarray(after, float)
    y = np.arange(len(names))
    c0, c1 = ROLES[roles[0]], ROLES[roles[1]]
    for yi, b, a in zip(y, before, after):
        ax.plot([b, a], [yi, yi], color=PALETTE["neutral"], linewidth=1.2, zorder=1)
    ax.scatter(before, y, color=c0, s=28, zorder=2, label=labels[0], edgecolor="white", linewidth=0.5)
    ax.scatter(after, y, color=c1, s=28, zorder=3, label=labels[1], edgecolor="white", linewidth=0.5)
    if annotate:
        span = float(np.nanmax(np.r_[before, after]) - np.nanmin(np.r_[before, after])) + 1e-9
        for yi, b, a in zip(y, before, after):
            ax.text(max(a, b) + 0.03 * span, yi, fmt.format(a - b), va="center", ha="left",
                    fontsize=plt.rcParams["font.size"] * 0.85, color=c1 if a >= b else PALETTE["coral"])
    ax.set_yticks(y)
    ax.set_yticklabels(list(names))
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.legend(loc="lower right")


def make_calibration(ax, probs, outcomes, labels, roles=None, colors=None, n_bins=10, show_ece=True):
    """Reliability diagram: mean predicted probability against observed frequency per bin, with ECE per
    series in the legend. `probs`, `outcomes`: lists of 1D arrays (predicted probability of the positive
    class, and 0/1 outcomes)."""
    cols = _colors(len(probs), colors, roles)
    ax.plot([0, 1], [0, 1], color=PALETTE["neutral"], linestyle="--", linewidth=0.9, zorder=1)
    edges = np.linspace(0, 1, n_bins + 1)
    for i, (p, o, lab) in enumerate(zip(probs, outcomes, labels)):
        p = np.asarray(p, float)
        o = np.asarray(o, float)
        xs, ys, ece = [], [], 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
            if m.sum() == 0:
                continue
            xs.append(p[m].mean())
            ys.append(o[m].mean())
            ece += m.mean() * abs(p[m].mean() - o[m].mean())
        txt = f"{lab} (ECE {ece:.3f})" if show_ece else lab
        ax.plot(xs, ys, marker="o", color=cols[i], label=txt)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_aspect("equal")
    ax.legend(loc="upper left")


def make_roc_pr(ax, curves, kind="roc", roles=None, colors=None):
    """ROC or PR curves. `curves`: list of (x, y, label, area) with area optional (None). Chance line for ROC."""
    cols = _colors(len(curves), colors, roles)
    for i, (x, y, lab, area) in enumerate(curves):
        txt = lab if area is None else f"{lab} ({'AUC' if kind == 'roc' else 'AP'} {area:.3f})"
        ax.plot(x, y, color=cols[i], label=txt)
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color=PALETTE["neutral"], linestyle="--", linewidth=0.9)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
    else:
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.legend(loc="lower right" if kind == "roc" else "lower left")


def make_runs(ax, arms, values, roles=None, colors=None, ylabel=None, reported=None):
    """Every run as a dot per arm, the mean as a tick and its 95% t interval as a bar: the honest view of a
    handful of seeds (the results-analysis convention). `values`: list of 1D arrays, one per arm."""
    from scipy import stats as st  # optional dependency, only here
    cols = _colors(len(arms), colors, roles)
    rng = np.random.default_rng(0)
    for i, (a, v) in enumerate(zip(arms, values)):
        v = np.asarray(v, float)
        jitter = rng.uniform(0.04, 0.22, size=len(v))
        ax.scatter(np.full(len(v), i) + jitter, v, color=cols[i], s=16, alpha=0.85, zorder=3, edgecolor="white", linewidth=0.4)
        m = v.mean()
        if len(v) > 1:
            h = st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
            ax.plot([i - 0.1, i - 0.1], [m - h, m + h], color=cols[i], linewidth=1.2, zorder=2)
        ax.plot([i - 0.17, i - 0.03], [m, m], color=cols[i], linewidth=1.8, zorder=4)
    if reported is not None:
        ax.axhline(reported, color=PALETTE["neutral"], linestyle="--", linewidth=0.9)
        ax.text(len(arms) - 0.45, reported, "reported", va="bottom", ha="right",
                fontsize=plt.rcParams["font.size"] * 0.8, color=PALETTE["ink"])
    ax.set_xlim(-0.5, len(arms) - 0.4)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms)
    if ylabel:
        ax.set_ylabel(ylabel)


def panel_labels(axes, loc=(-0.12, 1.04)):
    """(a), (b), ... in bold at the top left of each panel."""
    for i, ax in enumerate(np.ravel(axes)):
        ax.text(loc[0], loc[1], f"({chr(97 + i)})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")


def finalize(fig, out_stem, formats=("pdf", "png"), dpi=300, title_case_pass=True, close=True):
    """Title Case every axes, tight layout, save PDF (for the paper) and PNG (to look at). Returns the paths."""
    if title_case_pass:
        for ax in fig.get_axes():
            apply_title_case(ax)
    try:
        fig.tight_layout(pad=0.3)
    except Exception:
        pass
    out_stem = str(out_stem)
    os.makedirs(os.path.dirname(os.path.abspath(out_stem)), exist_ok=True)
    paths = []
    for f in formats:
        p = f"{out_stem}.{f}"
        fig.savefig(p, dpi=dpi)
        paths.append(p)
    if close:
        plt.close(fig)
    return paths


# ---------------------------------------------------------------- colour checks

def _lin(c):
    return [((v / 12.92) if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in c]


def luminance(hex_color):
    r, g, b = _lin(to_rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a, b):
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _lab(rgb):
    r, g, b = _lin(rgb)
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = (0.2126 * r + 0.7152 * g + 0.0722 * b)
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


_CVD = {
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
}


def _cvd(rgb, kind):
    """Machado et al. 2009 full-severity simulation, applied in linear RGB; returns sRGB in 0..1."""
    M = _CVD[kind]
    lin = _lin(rgb)
    out = [min(1.0, max(0.0, sum(M[i][j] * lin[j] for j in range(3)))) for i in range(3)]
    return [(12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055) for v in out]


def delta_e(a, b):
    la, lb = _lab(to_rgb(a)), _lab(to_rgb(b))
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(la, lb)))


def check_palette(colors=None, names=None):
    """Contrast of each colour against white and the smallest pairwise distance under normal, deutan and protan
    vision. A pair under dE 20 is hard to tell apart; vary marker or line style as well for such pairs."""
    colors = list(colors or SERIES)
    names = list(names or SERIES_NAMES[:len(colors)])
    print(f"{'colour':<9}{'hex':<9}{'on white':>9}")
    for n, c in zip(names, colors):
        print(f"{n:<9}{c:<9}{contrast_ratio(c, '#FFFFFF'):>9.2f}")
    worst = {}
    for kind in ("normal", "deutan", "protan"):
        best = (1e9, ("", ""))
        for i in range(len(colors)):
            for j in range(i + 1, len(colors)):
                a, b = colors[i], colors[j]
                if kind != "normal":
                    a, b = _cvd(to_rgb(a), kind), _cvd(to_rgb(b), kind)
                d = delta_e(a, b)
                if d < best[0]:
                    best = (d, (names[i], names[j]))
        worst[kind] = best
        print(f"smallest pairwise distance ({kind}): dE {best[0]:.1f} between {best[1][0]} and {best[1][1]}")
    return worst


# ---------------------------------------------------------------- demo and CLI

def _demo(outdir):
    apply_house_style()
    rng = np.random.default_rng(1)
    fig, ax = subplots(width="column")
    make_grouped_bar(ax, ["BraTS", "LiTS", "KiTS"], [[0.84, 0.79, 0.81], [0.87, 0.83, 0.86]],
                     ["Strong baseline", "ours"], roles=["baseline", "ours"], ylabel="dice score", annotate=True,
                     fmt="{:.2f}", errors=[[0.01, 0.012, 0.01], [0.008, 0.01, 0.009]], ylim=(0.7, 0.92))
    finalize(fig, os.path.join(outdir, "demo_bar"))

    fig, ax = subplots(width="column")
    x = np.arange(1, 21)
    y1 = 0.6 + 0.3 * (1 - np.exp(-x / 6))
    y2 = 0.6 + 0.25 * (1 - np.exp(-x / 8))
    make_trend(ax, x, [y1, y2], ["ours", "baseline"], roles=["ours", "baseline"],
               bands=[(y1 - 0.02, y1 + 0.02), (y2 - 0.02, y2 + 0.02)], xlabel="labelled fraction (%)", ylabel="AUROC")
    finalize(fig, os.path.join(outdir, "demo_trend"))

    fig, ax = subplots(width="column", aspect=0.8)
    make_heatmap(ax, rng.uniform(0.6, 0.95, (4, 5)), x_labels=["site a", "site b", "site c", "site d", "site e"],
                 y_labels=["unet", "nnU-Net", "SAM-Med", "ours"], annotate=True, cbar_label="dice score")
    finalize(fig, os.path.join(outdir, "demo_heatmap"))

    fig, ax = subplots(width="column", aspect=0.9)
    make_paired_delta(ax, ["Age < 1", "Age 1-5", "Age 5-12", "Age 12-18", "External site"],
                      [0.80, 0.83, 0.86, 0.85, 0.74], [0.86, 0.87, 0.88, 0.88, 0.82], xlabel="AUROC", fmt="{:+.2f}")
    finalize(fig, os.path.join(outdir, "demo_delta"))

    fig, ax = subplots(width="column", aspect=1.0)
    p1 = rng.uniform(0, 1, 2000)
    o1 = (rng.uniform(0, 1, 2000) < p1).astype(float)
    p2 = np.clip(p1 ** 0.6, 0, 1)
    make_calibration(ax, [p1, p2], [o1, o1], ["ours", "baseline"], roles=["ours", "baseline"])
    finalize(fig, os.path.join(outdir, "demo_calibration"))

    fig, ax = subplots(width="column", aspect=1.0, subplot_kw={"projection": "polar"})
    make_radar(ax, ["dice", "HD95", "sensitivity", "specificity", "ECE"],
               [[0.9, 0.8, 0.85, 0.9, 0.8], [0.8, 0.7, 0.8, 0.85, 0.6]], ["ours", "baseline"],
               roles=["ours", "baseline"], rmin=0.4, rmax=1.0)
    finalize(fig, os.path.join(outdir, "demo_radar"))

    fig, ax = subplots(width="column")
    make_runs(ax, ["baseline", "ours"], [rng.normal(0.81, 0.01, 5), rng.normal(0.86, 0.008, 5)],
              roles=["baseline", "ours"], ylabel="test dice", reported=0.815)
    finalize(fig, os.path.join(outdir, "demo_runs"))

    fig, axes = subplots(1, 2, width="text", aspect=0.7)
    make_grouped_bar(axes[0], ["A", "B"], [[1, 2], [2, 3]], ["baseline", "ours"], roles=["baseline", "ours"], ylabel="score")
    make_trend(axes[1], x, [y1], ["ours"], roles=["ours"], xlabel="epoch", ylabel="loss")
    panel_labels(axes)
    finalize(fig, os.path.join(outdir, "demo_panels"))
    print(f"demo figures written to {outdir}")


def _swatch(out):
    apply_house_style()
    fig, ax = plt.subplots(figsize=(6, 1.6))
    keys = [k for k in PALETTE if k != "paper"]
    for i, k in enumerate(keys):
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, color=PALETTE[k]))
        ax.text(i + 0.5, -0.15, f"{k}\n{PALETTE[k]}", ha="center", va="top", fontsize=7)
    ax.set_xlim(0, len(keys))
    ax.set_ylim(-0.6, 1)
    ax.axis("off")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"swatch written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("palette", help="print the palette with contrast and colour-vision checks")
    p.add_argument("--out", help="also write a swatch PNG here")
    d = sub.add_parser("demo", help="render one figure of each type into a folder, to look at")
    d.add_argument("outdir")
    t = sub.add_parser("titlecase", help="Title Case a string (for checking)")
    t.add_argument("text", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "palette":
        print(f"font: {installed_font() or 'NOT INSTALLED (fallback serif)'}")
        check_palette()
        if a.out:
            _swatch(a.out)
    elif a.cmd == "demo":
        os.makedirs(a.outdir, exist_ok=True)
        _demo(a.outdir)
    elif a.cmd == "titlecase":
        print(title_case(" ".join(a.text)))


if __name__ == "__main__":
    main()
