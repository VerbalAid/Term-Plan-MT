#!/usr/bin/env python3
"""Regenerate paper figures under docs/paper/figures/."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG = Path(__file__).resolve().parent / "figures"

BASELINE_CSV = ROOT / "results/ner_biollm/figures/scores_summary.csv"
FINETUNED_CSV = ROOT / "results/ner_biollm_finetuned/figures/scores_summary.csv"

# Table 5 (tab:delta) — 95% CI ΔBLEU only; S6 omitted (no CI)
DELTA_SYSTEMS = [
    "S1 NLLB",
    "S2 Mistral",
    "S3 GraphRAG",
    "S4 rerank",
    "S5 NLLB+boost",
    "S5 Mist+boost",
]
CI_LOW = [0.00, 0.00, 1.07, 1.18, -0.98, 1.10]
CI_HIGH = [0.00, 0.00, 11.10, 11.53, 0.66, 11.66]

SYSTEM_ORDER = ("s1", "s2", "s3", "s4", "s5", "s5_mistral", "s6")
XTICK_LABELS = ("S1", "S2", "S3", "S4", "S5", "S5M", "S6")


def _f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def load_panel(csv_path: Path) -> dict:
    by_label = {}
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_label[row["label"]] = row
    rows = [by_label[k] for k in SYSTEM_ORDER]
    ccr_pct = 100.0 * _f(rows[0], "ccr_dataset")
    return {
        "ccr_pct": ccr_pct,
        "bleu": [_f(r, "bleu") for r in rows],
        "chrf": [_f(r, "chrf") for r in rows],
        "comet": [_f(r, "comet") for r in rows],
        "htm": [_f(r, "htm") for r in rows],
        "rhtm": _f(rows[0], "htm_en_ref_dataset"),
    }


def plot_delta_bleu_ci(out: Path) -> None:
    y = np.arange(len(DELTA_SYSTEMS))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (lo, hi, lab) in enumerate(zip(CI_LOW, CI_HIGH, DELTA_SYSTEMS)):
        if lo > 0:
            color = "#00796b"
        elif hi < 0:
            color = "#c62828"
        elif lo < 0 < hi:
            color = "#757575"
        else:
            color = "#9e9e9e"
        if abs(hi - lo) < 0.01:
            ax.scatter([lo], [i], s=90, color=color, zorder=3)
        else:
            ax.hlines(i, lo, hi, colors=color, linewidth=4.5, zorder=2)
    ax.axvline(0, color="#333333", linewidth=0.9, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(DELTA_SYSTEMS, fontsize=11)
    ax.set_xlabel("95% bootstrap CI for paired ΔBLEU (fine-tuned − baseline NER)", fontsize=12)
    ax.set_title("Paired ΔBLEU: 95% confidence intervals", fontsize=13, fontweight="bold", pad=10)
    ax.grid(axis="x", alpha=0.35, linestyle="--")
    ax.set_xlim(-2.5, 13.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out)


def plot_corpus_metrics_panel(data: dict, out: Path) -> None:
    """Grouped bars: BLEU/chrF++ (left axis); COMET/HTM + rHTM ceiling (right axis, 0–1)."""
    n = len(XTICK_LABELS)
    x = np.arange(n)
    width = 0.19
    offsets = [-1.5, -0.5, 0.5, 1.5]

    fig, ax = plt.subplots(figsize=(14, 6.4))
    ax2 = ax.twinx()

    ax.bar(x + offsets[0] * width, data["bleu"], width, label="BLEU", color="#0173B2", zorder=2)
    ax.bar(x + offsets[1] * width, data["chrf"], width, label="chrF++", color="#DE8F05", zorder=2)
    ax2.bar(x + offsets[2] * width, data["comet"], width, label="COMET", color="#56B4E9", zorder=2)
    ax2.bar(x + offsets[3] * width, data["htm"], width, label="HTM", color="#029E73", zorder=2)
    ax2.axhline(
        data["rhtm"],
        color="#333333",
        linestyle="--",
        linewidth=1.4,
        label=f"rHTM ceiling ({data['rhtm']:.3f})",
        zorder=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(XTICK_LABELS, fontsize=12)
    ax.set_ylabel("BLEU / chrF++", fontsize=12)
    ax2.set_ylabel("COMET / HTM (0–1)", fontsize=12)
    ax.set_title(data["title"], fontsize=14, fontweight="bold", pad=10)

    left_hi = max(max(data["bleu"]), max(data["chrf"])) * 1.06
    right_hi = max(max(data["comet"]), max(data["htm"]), data["rhtm"]) * 1.12
    ax.set_ylim(0, left_hi)
    ax2.set_ylim(0, min(1.0, right_hi))

    ax.grid(axis="y", alpha=0.32, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=5,
        fontsize=10,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.6,
    )

    fig.subplots_adjust(bottom=0.20)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("Wrote", out)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plot_delta_bleu_ci(FIG / "figure_delta_bleu_gains.png")

    baseline = load_panel(BASELINE_CSV)
    finetuned = load_panel(FINETUNED_CSV)
    baseline["title"] = f"(a) Baseline NER (CCR = {baseline['ccr_pct']:.1f}%)"
    finetuned["title"] = f"(b) Fine-tuned NER (CCR = {finetuned['ccr_pct']:.1f}%)"

    plot_corpus_metrics_panel(baseline, FIG / "figure_metrics_baseline.png")
    plot_corpus_metrics_panel(finetuned, FIG / "figure_metrics_finetuned.png")


if __name__ == "__main__":
    main()
