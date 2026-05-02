"""Matplotlib helpers for the notebook.

Style matches the prior assignments: ``figure.figsize = (10, 5)`` set
globally, sentence-case labels, error bands at alpha 0.3, legends always.
The first two functions render the cube itself (unfolded 2D); the rest
render experiment results.
"""

from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

import cube


plt.rcParams["figure.figsize"] = (10, 5)


# Speedcubing-standard face colors. py222 face indices: U=0 R=1 F=2 D=3 L=4 B=5.
FACE_COLORS = {
    0: "#ffffff",  # U white
    1: "#ff0000",  # R red
    2: "#00b34a",  # F green
    3: "#ffd500",  # D yellow
    4: "#ff8c00",  # L orange
    5: "#0050ff",  # B blue
}

FACE_LABELS = ("U", "R", "F", "D", "L", "B")

# Layout of faces in the unfolded "cross" view, in (col, row) face-block coords.
_FACE_GRID_POS = {
    0: (1, 0),  # U on top
    4: (0, 1),  # L
    2: (1, 1),  # F
    1: (2, 1),  # R
    5: (3, 1),  # B
    3: (1, 2),  # D on bottom
}


# ----------------------------------------------------------------------
# Cube rendering
# ----------------------------------------------------------------------

def plot_unfolded(
    stickers: np.ndarray,
    ax: Axes | None = None,
    title: str | None = None,
    show_face_labels: bool = True,
) -> Axes:
    """Render the cube as an unfolded cross. Each face's 4 stickers occupy
    a 2x2 sub-block; within-face layout uses sticker order ``4f+0`` to
    ``4f+3`` as TL, TR, BL, BR. A solved face is a uniform 2x2 block."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    for f in range(cube.NUM_COLORS):
        face_col, face_row = _FACE_GRID_POS[f]
        x0 = face_col * 2
        y0 = -(face_row * 2)
        for k in range(4):
            sticker_idx = 4 * f + k
            color = FACE_COLORS[int(stickers[sticker_idx])]
            local_row = k // 2
            local_col = k % 2
            x = x0 + local_col
            y = y0 - local_row
            ax.add_patch(Rectangle(
                (x, y - 1), 1, 1,
                facecolor=color, edgecolor="black", linewidth=1.2,
            ))
        if show_face_labels:
            cx = x0 + 1
            cy = y0 - 0.25
            ax.text(
                cx, cy, FACE_LABELS[f],
                fontsize=10, va="top", ha="center", color="black",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="0.6", linewidth=0.5, alpha=0.85),
            )
    ax.set_xlim(-0.3, 8.3)
    ax.set_ylim(-6.3, 0.3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    return ax


def plot_solution_strip(states: Iterable[np.ndarray],
                         titles: Iterable[str] | None = None) -> plt.Figure:
    """Render a sequence of cube states left to right (e.g., a solution path)."""
    states = list(states)
    if titles is None:
        titles = [str(i) for i in range(len(states))]
    fig, axes = plt.subplots(1, len(states), figsize=(3 * len(states), 3))
    if len(states) == 1:
        axes = [axes]
    for ax, state, title in zip(axes, states, titles):
        plot_unfolded(state, ax=ax, title=title)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Experiment-result plots
# ----------------------------------------------------------------------

def plot_vstar_distribution(distances: np.ndarray) -> plt.Figure:
    """Histogram of V* over all states (log y-axis). Annotates the count
    at the worst-case depth."""
    counts = [int((distances == d).sum()) for d in range(int(distances.max()) + 1)]
    xs = list(range(len(counts)))
    fig, ax = plt.subplots()
    ax.bar(xs, counts, color="#2B5F8F", edgecolor="black", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xlabel("V*(s), moves to solve")
    ax.set_ylabel("number of states (log)")
    ax.annotate(
        f"{counts[-1]} states",
        xy=(len(counts) - 1, counts[-1]),
        xytext=(len(counts) - 3.5, counts[-1] * 50),
        fontsize=10, ha="center",
        arrowprops=dict(arrowstyle="-", lw=0.8, color="black"),
    )
    fig.tight_layout()
    return fig


def plot_training_curve(history: list[dict],
                         label: str = "DAVI",
                         supervised_history: list[dict] | None = None) -> plt.Figure:
    """MAE vs iteration. Marks the best-MAE checkpoint with a dot.
    If ``supervised_history`` is given, overlay the supervised curve."""
    fig, ax = plt.subplots()
    iters = [h["iter"] for h in history]
    mae = [h.get("mae", np.nan) for h in history]
    ax.plot(iters, mae, color="#2B5F8F", lw=1.6, label=label)
    if any(not np.isnan(m) for m in mae):
        best_idx = int(np.nanargmin(mae))
        ax.scatter([iters[best_idx]], [mae[best_idx]],
                   color="#2B5F8F", s=70, edgecolor="black", zorder=4,
                   label=f"best ({mae[best_idx]:.2f})")
    if supervised_history is not None:
        s_iters = [h["iter"] for h in supervised_history]
        s_mae = [h["mae"] for h in supervised_history]
        ax.plot(s_iters, s_mae, color="#4A7C3A", lw=1.6, label="Supervised")
    ax.set_xlabel("iteration")
    ax.set_ylabel("MAE vs V* (moves)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_scatter_vs_vstar(true_vstar: np.ndarray,
                           pred: np.ndarray,
                           title: str | None = None) -> plt.Figure:
    """Scatter plot of predicted V_theta(s) against true V*(s). The dashed
    line is y=x. Cluster around y=x with a small bias is the expected look."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(true_vstar, pred, alpha=0.3, s=30, color="#2B5F8F", edgecolor="none")
    lo = float(min(true_vstar.min(), pred.min()))
    hi = float(max(true_vstar.max(), pred.max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.7, label="y = x")
    ax.set_xlabel("V*(s) (true)")
    ax.set_ylabel(r"$V_\theta(s)$ (predicted)")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(alpha=0.3)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_search_performance(per_depth_stats: dict[str, dict[int, dict]],
                             metric: str = "nodes_expanded",
                             ylabel: str | None = None,
                             log_y: bool = False) -> plt.Figure:
    """Plot a per-depth metric across solvers.

    ``per_depth_stats`` is ``{solver_name: {depth: {"mean": x, "std": y}}}``.
    ``metric`` is just used to title; the values come pre-summarised.
    """
    fig, ax = plt.subplots()
    colors = {"davi_bwas": "#2B5F8F", "supervised_bwas": "#4A7C3A",
              "bfs": "#A63D2A", "optimal": "#6B6760"}
    markers = {"davi_bwas": "o", "supervised_bwas": "^",
               "bfs": "s", "optimal": "x"}
    labels = {"davi_bwas": "DAVI + BWAS", "supervised_bwas": "Supervised + BWAS",
              "bfs": "BFS from start", "optimal": "optimal oracle"}
    for solver, by_depth in per_depth_stats.items():
        depths = sorted(by_depth.keys())
        means = np.array([by_depth[d]["mean"] for d in depths])
        stds = np.array([by_depth[d].get("std", 0.0) for d in depths])
        ax.plot(depths, means, marker=markers.get(solver, "o"),
                color=colors.get(solver, None), lw=1.6,
                label=labels.get(solver, solver))
        if (stds > 0).any():
            ax.fill_between(depths, means - stds, means + stds,
                            color=colors.get(solver, None), alpha=0.3)
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("scramble depth")
    ax.set_ylabel(ylabel or metric)
    ax.legend()
    ax.grid(alpha=0.3, which="both" if log_y else "major")
    fig.tight_layout()
    return fig


def plot_lambda_ablation(lam_results: dict[float, dict[str, float]]) -> plt.Figure:
    """Three side-by-side panels: solve rate, mean excess, mean nodes vs lambda."""
    lambdas = sorted(lam_results.keys())
    rates = [lam_results[l]["solve_rate"] for l in lambdas]
    excesses = [lam_results[l]["mean_excess"] for l in lambdas]
    nodes = [lam_results[l]["mean_nodes"] for l in lambdas]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, ys, ylabel in zip(
        axes, [rates, excesses, nodes],
        ["solve rate", "mean excess over V*", "mean nodes expanded"],
    ):
        ax.plot(lambdas, ys, marker="o", color="#2B5F8F", lw=1.6, markersize=8)
        ax.set_xlabel(r"$\lambda$")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].set_ylim(-0.05, 1.05)
    fig.tight_layout()
    return fig
