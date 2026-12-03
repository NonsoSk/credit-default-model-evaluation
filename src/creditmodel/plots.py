"""Figures for the report and the presentation. Each writes a PDF and a PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .models import MODEL_LABELS  # noqa: E402

ACCENT = "#1f4e79"
GREY = "#6b6b6b"
LIGHT = "#b5b5b5"
TEXT_WIDTH_IN = 6.0
STYLE = {
    "logistic": {"color": ACCENT, "lw": 1.6, "ls": "-"},
    "lightgbm": {"color": GREY, "lw": 1.0, "ls": "--"},
    "fico_only": {"color": LIGHT, "lw": 1.2, "ls": "-"},
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Latin Modern Roman", "cmr10", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.1,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def _save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=220)
    plt.close(fig)


def _pct(ax, axis: str = "y") -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def vintages(by_year: dict, out_dir: Path) -> None:
    """Default rate and loan count by issue year, with the splits marked."""
    years = sorted(int(y) for y in by_year)
    rate = [
        by_year[str(y)]["default_rate"] if str(y) in by_year else by_year[y]["default_rate"]
        for y in years
    ]
    n = [by_year[str(y)]["n"] if str(y) in by_year else by_year[y]["n"] for y in years]
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(TEXT_WIDTH_IN, 3.0), sharex=True, height_ratios=[1.4, 1]
    )
    spans = [
        (2006.5, 2013.5, "Train"),
        (2013.5, 2014.5, "Valid."),
        (2014.5, 2015.5, "Test"),
        (2015.5, 2018.5, "Excluded"),
    ]
    for lo, hi, label in spans:
        shade = "#f0f0f0" if label == "Excluded" else None
        if shade:
            for ax in (ax1, ax2):
                ax.axvspan(lo, hi, color=shade, lw=0, zorder=0)
        ax1.text((lo + hi) / 2, 0.29, label, ha="center", va="top", fontsize=7.5, color=GREY)
    for x in (2013.5, 2014.5, 2015.5):
        for ax in (ax1, ax2):
            ax.axvline(x, color=LIGHT, lw=0.6)
    ax1.plot(years, rate, color=ACCENT, marker="o", ms=3)
    ax1.set_ylabel("Default rate")
    ax1.set_ylim(0.1, 0.29)
    _pct(ax1)
    ax2.bar(years, np.asarray(n) / 1000, color=LIGHT, width=0.6)
    ax2.set_ylabel("Loans (thousands)")
    ax2.set_xticks(years, [str(y) for y in years])
    ax2.set_xlabel("Year of issue")
    _save(fig, out_dir, "fig_vintages")


def roc_and_acceptance(y: np.ndarray, scores: dict[str, np.ndarray], out_dir: Path) -> None:
    from sklearn.metrics import roc_curve

    from .evaluation import acceptance_curve, auc

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.6))
    for name in ("fico_only", "lightgbm", "logistic"):
        fpr, tpr, _ = roc_curve(y, scores[name])
        ax1.plot(
            fpr, tpr, label=f"{MODEL_LABELS[name]} ({auc(y, scores[name]):.3f})", **STYLE[name]
        )
        curve = acceptance_curve(y, scores[name], np.round(np.arange(0.3, 1.0001, 0.01), 2))
        ax2.plot(curve["approval_rate"], curve["default_rate_approved"], **STYLE[name])
    ax1.plot([0, 1], [0, 1], color=LIGHT, lw=0.6, ls=":")
    ax1.set_xlabel("Share of repaid loans flagged")
    ax1.set_ylabel("Share of defaults flagged")
    ax1.legend(loc="lower right", title="AUC, 2015", title_fontsize=8)
    ax1.set_title("Ranking", loc="left")
    ax2.axhline(y.mean(), color=LIGHT, lw=0.6, ls=":")
    ax2.text(0.31, y.mean() + 0.003, "approve all", fontsize=7.5, color=GREY)
    ax2.set_xlabel("Approval rate")
    ax2.set_ylabel("Default rate of approved loans")
    ax2.set_title("Use", loc="left")
    _pct(ax2, "x")
    _pct(ax2, "y")
    _save(fig, out_dir, "fig_roc_acceptance")


def calibration(deciles_raw: pd.DataFrame, deciles_cal: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.55, 2.6))
    hi = max(deciles_cal["observed"].max(), deciles_raw["predicted"].max()) * 1.05
    ax.plot([0, hi], [0, hi], color=LIGHT, lw=0.6)
    ax.plot(
        deciles_raw["predicted"],
        deciles_raw["observed"],
        color=GREY,
        marker="s",
        ms=3,
        lw=0.9,
        label="As fitted, 2007 to 2013",
    )
    ax.plot(
        deciles_cal["predicted"],
        deciles_cal["observed"],
        color=ACCENT,
        marker="o",
        ms=3.5,
        lw=1.3,
        label="Recalibrated on 2014",
    )
    ax.set_xlabel("Predicted default rate")
    ax.set_ylabel("Observed default rate, 2015")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    _pct(ax, "x")
    _pct(ax, "y")
    ax.legend(loc="upper left")
    _save(fig, out_dir, "fig_calibration")


def groups(
    table: pd.DataFrame, title: str, out_dir: Path, name: str, legend: str = "lower right"
) -> None:
    """Observed against predicted default rate by group (dot plot)."""
    table = table.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.55, 3.2))
    pos = np.arange(len(table))[::-1]
    for i, row in table.iterrows():
        ax.plot([row["mean_predicted"], row["default_rate"]], [pos[i], pos[i]], color=LIGHT, lw=1)
    ax.scatter(
        table["mean_predicted"],
        pos,
        color="white",
        edgecolor=ACCENT,
        s=22,
        zorder=3,
        label="Predicted",
    )
    ax.scatter(table["default_rate"], pos, color=ACCENT, s=22, zorder=3, label="Observed")
    ax.set_yticks(pos, table["label"])
    ax.set_title(title, loc="left")
    _pct(ax, "x")
    ax.legend(loc=legend, fontsize=7.5)
    _save(fig, out_dir, name)
