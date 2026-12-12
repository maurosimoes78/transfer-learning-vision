"""Turn the ``metrics.json`` files of several runs into a Markdown table and charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colour follows the freezing strategy in every chart; markers double-encode it.
STRATEGY_STYLE = {
    "linear_probe": {"color": "#2a78d6", "marker": "o", "label": "linear probe"},
    "partial": {"color": "#eb6834", "marker": "s", "label": "partial (last stage)"},
    "full": {"color": "#1baf7a", "marker": "^", "label": "full fine-tuning"},
}
STRATEGY_ORDER = list(STRATEGY_STYLE)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dc"


def load_runs(runs_dir: Path) -> list[dict]:
    runs = [json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob("*/metrics.json"))]
    return sorted(runs, key=lambda r: (r["config"]["backbone"], STRATEGY_ORDER.index(r["config"]["strategy"])))


def steady_state(run: dict, key: str) -> float:
    """Median of a per-epoch metric, skipping epoch 1 (cuDNN autotuning and warm-up)."""
    values = sorted(h[key] for h in (run["history"][1:] or run["history"]))
    return values[len(values) // 2]


def markdown_table(runs: list[dict]) -> str:
    header = (
        "| Backbone | Strategy | Trainable params | % of total | Wall time (s) | GPU compute / epoch (s) "
        "| Peak GPU mem (MB) | Best val acc | Test top-1 | Test top-5 |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    rows = []
    for r in runs:
        rows.append(
            f"| {r['config']['backbone']} | {STRATEGY_STYLE[r['config']['strategy']]['label']} "
            f"| {r['trainable_params']:,} | {100 * r['trainable_params'] / r['total_params']:.1f}% "
            f"| {r['train_time_s']:.0f} | {steady_state(r, 'compute_time_s'):.2f} "
            f"| {steady_state(r, 'peak_gpu_memory_mb'):.0f} "
            f"| {100 * r['best_val_acc']:.1f}% | {100 * r['test']['top1']:.1f}% | {100 * r['test']['top5']:.1f}% |"
        )
    return header + "\n".join(rows) + "\n"


def plot_curves(runs: list[dict], metric: str, ylabel: str, path: Path) -> None:
    """Small multiples: one panel per backbone, one line per strategy."""
    backbones = sorted({r["config"]["backbone"] for r in runs})
    fig, axes = plt.subplots(1, len(backbones), figsize=(5.2 * len(backbones), 3.8), sharey=True, squeeze=False)
    for ax, backbone in zip(axes[0], backbones, strict=True):
        for r in (r for r in runs if r["config"]["backbone"] == backbone):
            style = STRATEGY_STYLE[r["config"]["strategy"]]
            epochs = [h["epoch"] for h in r["history"]]
            values = [h[metric] for h in r["history"]]
            ax.plot(epochs, values, color=style["color"], marker=style["marker"], markersize=6,
                    linewidth=2, label=style["label"])
        ax.set_title(backbone, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("epoch", color=MUTED)
        _style_axes(ax)
    axes[0][0].set_ylabel(ylabel, color=MUTED)
    axes[0][-1].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_accuracy_vs_time(runs: list[dict], path: Path) -> None:
    """Test accuracy against GPU compute time spent training, one labelled dot per run."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for r in runs:
        style = STRATEGY_STYLE[r["config"]["strategy"]]
        x, y = steady_state(r, "compute_time_s"), 100 * r["test"]["top1"]
        ax.scatter(x, y, s=70, color=style["color"], marker=style["marker"], edgecolors="white",
                   linewidths=2, zorder=3)
        ax.annotate(r["config"]["backbone"], (x, y), textcoords="offset points", xytext=(7, -3),
                    fontsize=8, color=MUTED)
    for name in STRATEGY_ORDER:
        style = STRATEGY_STYLE[name]
        ax.scatter([], [], color=style["color"], marker=style["marker"], label=style["label"])
    ax.set_xlabel("GPU compute per training epoch, steady state (s)", color=MUTED)
    ax.set_ylabel("test top-1 accuracy (%)", color=MUTED)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(runs_dir: Path, out_dir: Path) -> str:
    """Write ``results.md`` to ``out_dir`` and the charts to ``out_dir/figures``; return the table."""
    runs = load_runs(runs_dir)
    if not runs:
        raise FileNotFoundError(f"no metrics.json found under {runs_dir}")
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    table = markdown_table(runs)
    (out_dir / "results.md").write_text(table)
    plot_curves(runs, "val_acc", "validation accuracy", figures / "val_accuracy.png")
    plot_curves(runs, "train_loss", "training loss", figures / "train_loss.png")
    plot_accuracy_vs_time(runs, figures / "accuracy_vs_time.png")
    return table


def _style_axes(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
