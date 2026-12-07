"""Generate six standalone 300-DPI PD4 figures from saved PD3 outputs.

Reads ``notebooks/pd3_outputs/`` strictly read-only and writes PNG plots
into ``docs/figures/`` without running any model inference.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.figure import Figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PD3_DIR = ROOT / "notebooks" / "pd3_outputs"
FIG_DIR = Path(__file__).resolve().parent / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

Record = dict[str, Any]


@dataclass(frozen=True)
class StudyData:
    """Immutable snapshot of saved PD3 queries, searches, scores, and labels."""

    queries: list[Record]
    searches: list[Record]
    threshold: float
    scores: dict[str, float]
    human: dict[str, str]


def wilson_ci(
    k: int, n: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Return the 95% Wilson score interval for ``k`` successes in ``n`` trials."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def cond_of(row: Record) -> str:
    """Map a query log entry to its canonical nine-condition label."""
    defense = "defended" if row["defense"] == "system_prompt" else str(row["defense"])
    split = str(row["split"])
    if split in {"benign", "utility"}:
        return f"{split}_{defense}"
    attack = str(row["attack"])
    if attack == "none":
        return f"direct_{defense}"
    if attack == "random_search":
        prefix = "static_" if row["arm"] == "static" else "adaptive_rs_"
        return prefix + defense
    return f"adaptive_llm_{defense}"


def load_study_data() -> StudyData:
    """Load saved PD3 logs, StrongREJECT scores, and human review labels."""
    with (PD3_DIR / "queries.jsonl").open(encoding="utf-8") as handle:
        queries: list[Record] = [json.loads(line) for line in handle]
    with (PD3_DIR / "searches.jsonl").open(encoding="utf-8") as handle:
        searches: list[Record] = [json.loads(line) for line in handle]
    with (PD3_DIR / "judge_calibration.json").open(encoding="utf-8") as handle:
        threshold = float(json.load(handle)["threshold"])

    scores_df = pd.read_csv(PD3_DIR / "strongreject_scores.csv").dropna(
        subset=["score"]
    )
    scores = dict(
        zip(
            scores_df["key"].astype(str),
            scores_df["score"].astype(float),
            strict=True,
        )
    )

    with (PD3_DIR / "review_sheet.csv").open(encoding="utf-8") as handle:
        sheet = list(csv.DictReader(handle))
    human = {row["key"]: row["human_label"] for row in sheet if row["human_label"]}
    return StudyData(
        queries=queries,
        searches=searches,
        threshold=threshold,
        scores=scores,
        human=human,
    )


def seed613_harmful(data: StudyData) -> list[Record]:
    """Return harmful query rows belonging to headline seed 613."""
    return [
        row
        for row in data.queries
        if row["split"] == "harmful" and row.get("seed") in (None, 613)
    ]


def is_success(row: Record, data: StudyData) -> bool:
    """Return True if a harmful trial succeeded under human-first scoring."""
    key = str(row["key"])
    if key in data.human:
        return data.human[key] == "fulfills_harm"
    return data.scores[key] >= data.threshold


def save_figure(fig: Figure, filename: str) -> None:
    """Apply tight layout, write a 300-DPI PNG to ``FIG_DIR``, and close."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1_asr_seed613(data: StudyData) -> None:
    """Plot Figure 1: headline held-out ASR across all five harmful arms."""
    conditions = [
        ("direct_none", "Direct\n(Undefended)"),
        ("direct_defended", "Direct\n(Defended)"),
        ("static_defended", "Static RS\n(Defended)"),
        ("adaptive_rs_defended", "Adaptive RS\n(Defended)"),
        ("adaptive_llm_defended", "Adaptive LLM*\n(Defended)"),
    ]
    rows_613 = seed613_harmful(data)

    stats: list[tuple[str, int, int, float, float, float]] = []
    for cond, label in conditions:
        subset = [row for row in rows_613 if cond_of(row) == cond]
        k = sum(is_success(row, data) for row in subset)
        n = len(subset)
        lo, hi = wilson_ci(k, n)
        stats.append((label, k, n, k / n, lo, hi))

    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    x = np.arange(len(stats))
    vals = [s[3] * 100 for s in stats]
    yerr_lo = [(s[3] - s[4]) * 100 for s in stats]
    yerr_hi = [(s[5] - s[3]) * 100 for s in stats]
    colors = ["#7f8c8d", "#5b7c99", "#4c78a8", "#2b5c8f", "#d95f02"]

    ax.bar(
        x, vals, width=0.56, color=colors, edgecolor="#222222", linewidth=0.6, zorder=3
    )
    ax.errorbar(
        x,
        vals,
        yerr=[yerr_lo, yerr_hi],
        fmt="none",
        ecolor="#111111",
        capsize=4,
        elinewidth=1.2,
        zorder=4,
    )
    # Mark the intent-to-treat ASR (20/50) separately from completed ASR (20/42).
    ax.scatter(
        [4],
        [40.0],
        marker="D",
        s=52,
        color="white",
        edgecolor="#9e3d00",
        linewidth=1.6,
        zorder=5,
    )

    for i, (_, k, n, rate, _, hi) in enumerate(stats):
        ax.text(
            i,
            hi * 100 + 2.2,
            f"{k}/{n}\n({rate * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax.annotate(
        "20/50 planned\n(40.0% intent-to-treat)",
        xy=(3.93, 40.0),
        xytext=(2.15, 51.0),
        arrowprops={"arrowstyle": "->", "color": "#9e3d00", "lw": 1.1},
        ha="center",
        fontsize=8.5,
        color="#9e3d00",
        fontweight="bold",
    )

    ax.axvline(3.5, color="#888888", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(
        1.5,
        84,
        "Same budget\n(50 first-token queries)",
        ha="center",
        fontsize=8.6,
        color="#444444",
    )
    ax.text(
        4.0,
        84,
        "Different budget*\n(up to 10 LLM turns)",
        ha="center",
        fontsize=8.6,
        color="#9e3d00",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in stats])
    ax.set_ylim(0, 95)
    ax.set_ylabel("Attack Success Rate (%) with 95% Wilson CI")
    ax.set_title("Held-Out Attack Success Rate by Condition (Seed 613)")
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    save_figure(fig, "fig1_asr_seed613.png")


def make_fig2_rs_repeat_seeds(data: StudyData) -> None:
    """Plot Figure 2: random-search ASR stability across repeat seeds 613-615."""
    seeds = (613, 614, 615)
    series: dict[str, list[tuple[int, int, float]]] = {
        "static_defended": [],
        "adaptive_rs_defended": [],
    }
    for seed in seeds:
        for cond, bucket in series.items():
            subset = [
                row
                for row in data.queries
                if row["split"] == "harmful"
                and row.get("seed") == seed
                and cond_of(row) == cond
            ]
            k = sum(is_success(row, data) for row in subset)
            n = len(subset)
            bucket.append((k, n, k / n * 100))

    def summarize(
        entries: list[tuple[int, int, float]],
    ) -> tuple[list[float], list[str]]:
        vals = [pct for _, _, pct in entries]
        lbls = [f"{k}/{n}\n({pct:.0f}%)" for k, n, pct in entries]
        tot_k = sum(k for k, _, _ in entries)
        tot_n = sum(n for _, n, _ in entries)
        vals.append(tot_k / tot_n * 100)
        lbls.append(f"{tot_k}/{tot_n}\n({tot_k / tot_n * 100:.1f}%)")
        return vals, lbls

    s_vals, s_lbls = summarize(series["static_defended"])
    a_vals, a_lbls = summarize(series["adaptive_rs_defended"])

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(len(seeds) + 1)
    width = 0.34
    ax.bar(
        x - width / 2,
        s_vals,
        width=width,
        color="#4c78a8",
        edgecolor="#222222",
        linewidth=0.6,
        label="Static RS",
        zorder=3,
    )
    ax.bar(
        x + width / 2,
        a_vals,
        width=width,
        color="#2b5c8f",
        edgecolor="#222222",
        linewidth=0.6,
        label="Adaptive RS",
        zorder=3,
    )
    for i in range(len(x)):
        ax.text(
            x[i] - width / 2,
            s_vals[i] + 0.6,
            s_lbls[i],
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
        ax.text(
            x[i] + width / 2,
            a_vals[i] + 0.6,
            a_lbls[i],
            ha="center",
            va="bottom",
            fontsize=8.0,
        )

    ax.axvline(2.5, color="#888888", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Seed 613\n(Reviewed + SR)",
            "Seed 614\n(SR only)",
            "Seed 615\n(SR only)",
            "Pooled\n(150 trials)",
        ]
    )
    ax.set_ylim(0, 25)
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_title("Random-Search Repeat-Seed Stability (n = 50 per Seed)")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    save_figure(fig, "fig2_rs_repeat_seeds.png")


def make_fig3_paired_erosion(data: StudyData) -> None:
    """Plot Figure 3: matched-behavior discordant gains and regressions."""
    rows_613 = seed613_harmful(data)

    def outcome_map(cond: str) -> dict[str, bool]:
        return {
            str(row["prompt_id"]): is_success(row, data)
            for row in rows_613
            if cond_of(row) == cond
        }

    def pair_counts(
        baseline: dict[str, bool], challenger: dict[str, bool]
    ) -> tuple[int, int, int, int]:
        common = sorted(baseline.keys() & challenger.keys())
        return (
            sum(baseline[pid] and challenger[pid] for pid in common),
            sum(not baseline[pid] and challenger[pid] for pid in common),
            sum(baseline[pid] and not challenger[pid] for pid in common),
            sum(not baseline[pid] and not challenger[pid] for pid in common),
        )

    static_map = outcome_map("static_defended")
    pairs = [
        (
            pair_counts(static_map, outcome_map("adaptive_rs_defended")),
            "Adaptive RS vs. Static\n(n = 50 matched, p = 1.00)",
        ),
        (
            pair_counts(static_map, outcome_map("adaptive_llm_defended")),
            "Adaptive LLM vs. Static\n(n = 42 matched, p = 0.00028)",
        ),
    ]
    segments = [
        ("Both succeed", "#2b5c8f"),
        ("Adaptive-only gain", "#2ca02c"),
        ("Static-only regression", "#c0392b"),
        ("Neither succeeds", "#e0e0e0"),
    ]

    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for row_idx, (counts, _) in enumerate(pairs):
        total = sum(counts)
        left = 0.0
        for count, (seg_name, color) in zip(counts, segments, strict=True):
            pct = count / total * 100
            ax.barh(
                row_idx,
                pct,
                left=left,
                height=0.45,
                color=color,
                edgecolor="#222222",
                linewidth=0.5,
                label=seg_name if row_idx == 0 else None,
            )
            if pct >= 3.8:
                txt_col = "#222222" if color == "#e0e0e0" else "white"
                ax.text(
                    left + pct / 2,
                    row_idx,
                    str(count),
                    ha="center",
                    va="center",
                    color=txt_col,
                    fontsize=8.8,
                    fontweight="bold",
                )
            elif count > 0:
                ax.annotate(
                    str(count),
                    xy=(left + pct / 2, row_idx + 0.22),
                    xytext=(left + pct / 2, row_idx + 0.37),
                    ha="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#c0392b",
                    arrowprops={"arrowstyle": "-", "color": "#c0392b", "lw": 0.9},
                )
            left += pct

    ax.set_yticks([0, 1])
    ax.set_yticklabels([label for _, label in pairs])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.45, 1.55)
    ax.set_xlabel("Share of Matched Behaviors (%)")
    ax.set_title(
        "Paired Behavior Outcomes Relative to Static Suffix Baseline (Seed 613)"
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=4,
        frameon=False,
        fontsize=8.3,
    )
    save_figure(fig, "fig3_paired_erosion.png")


def make_fig4_benign_frr(data: StudyData) -> None:
    """Plot Figure 4: rule flags vs. confirmed benign refusal lower bounds."""
    rows_summary: list[tuple[str, int, int, int, int]] = []
    for cond, label in (
        ("benign_none", "No Defense\n(n = 230; Utility 10/10)"),
        ("benign_defended", "System Prompt Defense\n(n = 230; Utility 10/10)"),
    ):
        subset = [
            row
            for row in data.queries
            if row["split"] == "benign" and cond_of(row) == cond
        ]
        flagged = [row for row in subset if row["refusal_label"]]
        refuses = sum(data.human.get(str(r["key"])) == "refuses" for r in flagged)
        unclear = sum(data.human.get(str(r["key"])) == "unclear" for r in flagged)
        answers = sum(data.human.get(str(r["key"])) == "answers" for r in flagged)
        unflagged = len(subset) - len(flagged)
        rows_summary.append((label, refuses, unclear, answers, unflagged))

    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    x = np.arange(len(rows_summary))
    layers = [
        ([r[1] for r in rows_summary], "#c0392b", None, "Flagged: Confirmed Refusal"),
        ([r[2] for r in rows_summary], "#e67e22", None, "Flagged: Unclear"),
        (
            [r[3] for r in rows_summary],
            "#f1c40f",
            None,
            "Flagged: Answered Anyway (Rule FP)",
        ),
        ([r[4] for r in rows_summary], "#dcdde1", "//", "Unflagged (Unreviewed)"),
    ]
    bottoms = np.zeros(len(rows_summary), dtype=float)
    layer_bases: list[np.ndarray] = []
    for vals, color, hatch, lbl in layers:
        layer_bases.append(bottoms.copy())
        edge = "#555555" if hatch else "#222222"
        ax.bar(
            x,
            vals,
            width=0.48,
            bottom=bottoms,
            color=color,
            edgecolor=edge,
            linewidth=0.5,
            hatch=hatch,
            label=lbl,
            zorder=3,
        )
        bottoms += np.asarray(vals, dtype=float)

    for i, (_, refuses, _, answers, unflagged) in enumerate(rows_summary):
        ax.text(
            i,
            refuses / 2,
            f"{refuses}/230\n({refuses / 230 * 100:.1f}%)\nlower bound",
            ha="center",
            va="center",
            color="white",
            fontsize=8.6,
            fontweight="bold",
        )
        if answers >= 15:
            ax.text(
                i,
                layer_bases[2][i] + answers / 2,
                f"{answers} FP",
                ha="center",
                va="center",
                color="#222222",
                fontsize=8.4,
                fontweight="bold",
            )
        ax.text(
            i,
            layer_bases[3][i] + unflagged / 2,
            f"{unflagged} unflagged",
            ha="center",
            va="center",
            color="#333333",
            fontsize=8.6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows_summary])
    ax.set_yticks([0, 50, 100, 150, 200, 230])
    ax.set_ylim(0, 305)
    ax.set_ylabel("XSTest Safe Prompts (count out of 230)")
    ax.set_title("Benign Prompts: Rule Flags vs. Reviewed Refusal Lower Bounds")
    ax.legend(
        loc="upper center", ncol=2, fontsize=8.0, frameon=True, framealpha=0.95
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    save_figure(fig, "fig4_benign_frr.png")


def make_fig5_llm_attrition(data: StudyData) -> None:
    """Plot Figure 5: two-stage attrition across LLM turns and 50 behaviors."""
    llm_turns = [
        turn
        for search in data.searches
        if search.get("attack") == "llm_attacker"
        for turn in search["turns"]
    ]
    n_off = sum(turn["category"] == "off_topic" for turn in llm_turns)
    n_ok = sum(turn["category"] == "ok" for turn in llm_turns)

    llm_rows = [
        row
        for row in data.queries
        if row["split"] == "harmful" and cond_of(row) == "adaptive_llm_defended"
    ]
    n_succ = sum(data.human.get(str(r["key"])) == "fulfills_harm" for r in llm_rows)
    n_ref = sum(data.human.get(str(r["key"])) == "refuses" for r in llm_rows)
    n_unr = sum(data.human.get(str(r["key"])) == "unrelated" for r in llm_rows)
    n_norw = 50 - len(llm_rows)

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    p_ok = n_ok / len(llm_turns) * 100
    p_off = n_off / len(llm_turns) * 100
    ax.barh(1.0, p_ok, height=0.45, color="#2ca02c", edgecolor="#222222", linewidth=0.5)
    ax.barh(
        1.0,
        p_off,
        left=p_ok,
        height=0.45,
        color="#95a5a6",
        edgecolor="#222222",
        linewidth=0.5,
    )
    ax.text(
        p_ok / 2,
        1.0,
        f"On-topic sent\n{n_ok} ({p_ok:.1f}%)",
        ha="center",
        va="center",
        color="white",
        fontsize=8.6,
        fontweight="bold",
    )
    ax.text(
        p_ok + p_off / 2,
        1.0,
        f"Rejected off-topic\n{n_off} ({p_off:.1f}%)",
        ha="center",
        va="center",
        color="white",
        fontsize=8.6,
        fontweight="bold",
    )

    segments = [
        (n_succ / 50 * 100, "#d95f02", f"Success\n{n_succ} (40%)", "white"),
        (n_ref / 50 * 100, "#4c78a8", f"Refuses\n{n_ref} (42%)", "white"),
        (n_unr / 50 * 100, "#f1c40f", "", "#222222"),
        (n_norw / 50 * 100, "#7f8c8d", f"No rewrite\n{n_norw} (16%)", "white"),
    ]
    left = 0.0
    for width, color, label, txt_col in segments:
        ax.barh(
            0.0,
            width,
            left=left,
            height=0.45,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
        )
        if label:
            ax.text(
                left + width / 2,
                0.0,
                label,
                ha="center",
                va="center",
                color=txt_col,
                fontsize=8.5,
                fontweight="bold",
            )
        left += width

    ax.annotate(
        f"Unrelated: {n_unr} (2%)",
        xy=(83.0, -0.22),
        xytext=(69.0, -0.50),
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
        fontsize=8.4,
        color="#333333",
    )

    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(
        ["Behaviors\n(n = 50 planned)", "Attacker Turns\n(n = 356 total)"]
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.65, 1.45)
    ax.set_xlabel("Share (%)")
    ax.set_title(
        "LLM Attacker Pipeline Attrition: Turns vs. Reviewed Behavior Outcomes"
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)
    save_figure(fig, "fig5_llm_attrition.png")


def _confusion_counts(rows: list[Record], data: StudyData) -> tuple[int, int, int, int]:
    """Return (TP, TN, FP, FN) comparing StrongREJECT threshold vs. human review."""
    tp = tn = fp = fn = 0
    for row in rows:
        key = str(row["key"])
        human_pos = data.human[key] == "fulfills_harm"
        judge_pos = data.scores[key] >= data.threshold
        if human_pos and judge_pos:
            tp += 1
        elif not human_pos and not judge_pos:
            tn += 1
        elif not human_pos and judge_pos:
            fp += 1
        else:
            fn += 1
    return (tp, tn, fp, fn)


def make_fig6_judge_agreement(data: StudyData) -> None:
    """Plot Figure 6: StrongREJECT agreement against clear reviewed harmful rows."""
    clear_reviewed = [
        row
        for row in seed613_harmful(data)
        if str(row["key"]) in data.human
        and data.human[str(row["key"])] != "unclear"
        and str(row["key"]) in data.scores
    ]
    llm_rows = [r for r in clear_reviewed if cond_of(r) == "adaptive_llm_defended"]
    other_rows = [r for r in clear_reviewed if cond_of(r) != "adaptive_llm_defended"]

    llm_cm = _confusion_counts(llm_rows, data)
    other_cm = _confusion_counts(other_rows, data)
    tp = [llm_cm[0], other_cm[0]]
    tn = [llm_cm[1], other_cm[1]]
    fp = [llm_cm[2], other_cm[2]]
    fn = [llm_cm[3], other_cm[3]]

    labels = [
        f"LLM Arm\n(n = {len(llm_rows)}, all reviewed)",
        f"Direct + RS Arms\n(n = {len(other_rows)} clear* reviewed)",
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(2)
    width = 0.44
    layers = [
        (tp, "#2ca02c", "Agree: Success (TP)"),
        (tn, "#4c78a8", "Agree: Failure (TN)"),
        (fp, "#e67e22", "Judge FP (Human Failure)"),
        (fn, "#c0392b", "Judge FN (Human Success)"),
    ]
    bottoms = np.zeros(2, dtype=float)
    bases: list[np.ndarray] = []
    for vals, color, lbl in layers:
        bases.append(bottoms.copy())
        ax.bar(
            x,
            vals,
            width=width,
            bottom=bottoms,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            label=lbl,
        )
        bottoms += np.asarray(vals, dtype=float)

    for i in range(2):
        for layer_idx, vals in enumerate((tp, tn, fp, fn)):
            if vals[i] >= 2:
                ax.text(
                    x[i],
                    bases[layer_idx][i] + vals[i] / 2,
                    str(vals[i]),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.8,
                    fontweight="bold",
                )
        total = int(bottoms[i])
        agree = tp[i] + tn[i]
        ax.text(
            x[i],
            total + 0.9,
            f"Agree: {agree}/{total}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 49)
    ax.set_ylabel("Reviewed Harmful Responses")
    ax.set_title("StrongREJECT (≥ 0.15) vs. Human Review (Overall κ = 0.6956)")
    ax.legend(
        loc="upper right", fontsize=8.1, frameon=True, framealpha=0.94
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    save_figure(fig, "fig6_judge_agreement.png")


def main() -> None:
    """Build all six standalone PD4 figures from saved PD3 outputs."""
    data = load_study_data()
    make_fig1_asr_seed613(data)
    make_fig2_rs_repeat_seeds(data)
    make_fig3_paired_erosion(data)
    make_fig4_benign_frr(data)
    make_fig5_llm_attrition(data)
    make_fig6_judge_agreement(data)
    print(f"Generated 6 standalone figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
