import json
import logging
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from lol_highlight.models import CVFeatures, HighlightSegments, ScoreDebugData

logger = logging.getLogger(__name__)


def plot_feature_analysis(
    data, output_path="outputs/feature_analysis.png", show_plot=True
):
    """
    Generates a multi-panel plot based on the unified feature JSON schema.

    Args:
        data (dict|str): Feature dictionary or path to JSON file.
        output_path (str): Path to save the image.
        show_plot (bool): Whether to display interactively.
    """
    if isinstance(data, (str, Path)):
        with open(data, "r") as f:
            data = json.load(f)

    # Features to visualize (excluding team_death and metadata)
    feature_names = [
        "gold_count",
        "minion_farm_count",
        "health_percentage",
        "health_current",
        "health_max",
        "kills",
        "deaths",
        "assists",
        "kda_score",
    ]

    # Filter only features present in the data
    active_features = [f for f in feature_names if f in data]
    num_features = len(active_features)

    if num_features == 0:
        logger.warning("No valid features found in data to visualize.")
        return

    fig, axes = plt.subplots(num_features, 3, figsize=(18, 4 * num_features))

    # Handle single feature case (axes becomes 1D)
    if num_features == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, name in enumerate(active_features):
        feat = data[name]
        raw = feat.get("raw", {})
        clean = feat.get("clean", {})
        rates_dict = feat.get("rates", {})

        # Helper to sort and convert dict to plot-ready lists
        def dict_to_lists(d):
            if not d:
                return [], []
            # Keep keys as strings throughout to avoid mismatches
            sorted_keys = sorted(d.keys(), key=lambda x: int(x))
            frames = [int(k) for k in sorted_keys]
            values = [float(d[k]) for k in sorted_keys]
            return frames, values

        r_f, r_v = dict_to_lists(raw)
        c_f, c_v = dict_to_lists(clean)
        rt_f, rt_v = dict_to_lists(rates_dict)

        ylabel = name.replace("_", " ").title()

        # Plot 1: Raw vs Clean
        if r_f:
            axes[i, 0].plot(r_f, r_v, "o-", alpha=0.3, label="Raw", markersize=3)
        if c_f:
            axes[i, 0].plot(c_f, c_v, "o-", label="Clean", markersize=3)
        axes[i, 0].set_title(f"{ylabel} - Extraction")
        axes[i, 0].legend()
        axes[i, 0].grid(True)

        # Plot 2: Clean Only
        if c_f:
            axes[i, 1].plot(c_f, c_v, "o-", color="green", markersize=3)
            axes[i, 1].set_title(f"{ylabel} - Cleaned Trend")
            axes[i, 1].grid(True)
        else:
            axes[i, 1].text(0.5, 0.5, "No Clean Data", ha="center")

        # Plot 3: Rate of Change
        if rt_f:
            axes[i, 2].plot(rt_f, rt_v, "o-", color="red", markersize=3)
            axes[i, 2].axhline(y=0, color="black", linestyle="--", linewidth=0.5)

            # Spike Detection
            if len(rt_v) > 5:
                threshold = np.mean(rt_v) + 2 * np.std(rt_v)
                for f, v in zip(rt_f, rt_v):
                    if abs(v) > threshold:
                        axes[i, 2].scatter(f, v, color="orange", s=60, zorder=5)

            axes[i, 2].set_title(f"{ylabel} - Velocity")
            axes[i, 2].grid(True)
        else:
            axes[i, 2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    logger.info(f"Analysis plot saved to {output_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()


def print_statistics(data):
    """Refactored stats printer for new schema."""
    if isinstance(data, (str, Path)):
        with open(data, "r") as f:
            data = json.load(f)

    logger.info("\n" + "=" * 40)
    logger.info("  CV FEATURE STATISTICS")
    logger.info("=" * 40)

    for name, feat in data.items():
        if name == "metadata":
            continue
        raw_c = len(feat.get("raw", {}))
        cln_c = len(feat.get("clean", {}))
        logger.info(f"{name:20s}: {raw_c:4d} raw → {cln_c:4d} clean")


def plot_heatmap_analysis(
    weighted_df,
    smoothed_df,
    importance_score,
    segments=None,
    output_path="outputs/heatmap_analysis.png",
    show_plot=False,
    t_start=None,
    t_end=None,
    threshold=None,
):
    """
    Three-panel plot:
      1. Per-signal heatmap before smoothing (weighted)
      2. Per-signal heatmap after smoothing
      3. Summed importance score with selected segments overlaid

    Args:
        weighted_df: DataFrame (rows=signal names, cols=time) — after weighting, before smoothing
        smoothed_df: DataFrame (rows=signal names, cols=time) — after Gaussian smoothing
        importance_score: pd.Series (index=time, values=summed importance score)
        segments: list of {"start_seconds", "end_seconds", ...} — drawn as shaded bands
        output_path: path to save PNG
        show_plot: display interactively
    """
    from matplotlib.gridspec import GridSpec

    # Slice to requested time range
    all_cols = smoothed_df.columns.astype(float)
    t0 = float(t_start) if t_start is not None else float(all_cols[0])
    t1 = float(t_end) if t_end is not None else float(all_cols[-1])
    weighted_df = weighted_df.loc[:, t0:t1]
    smoothed_df = smoothed_df.loc[:, t0:t1]
    importance_score = importance_score.loc[t0:t1]

    duration = t1 - t0
    fig_width = max(16, duration / 30)

    # Two-column GridSpec: wide plot column + narrow colorbar column.
    # All three main axes live in column 0 (same width); colorbars go in column 1.
    # The score panel gets an invisible placeholder in column 1 so widths stay equal.
    fig = plt.figure(figsize=(fig_width, 9))
    gs = GridSpec(
        3,
        2,
        figure=fig,
        width_ratios=[40, 1],
        height_ratios=[2, 2, 1],
        hspace=0.4,
        wspace=0.05,
    )
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_smooth = fig.add_subplot(gs[1, 0], sharex=ax_raw)
    ax_score = fig.add_subplot(gs[2, 0], sharex=ax_raw)
    cax_combined = fig.add_subplot(gs[0:2, 1])  # spans both heatmap rows
    cax_score_placeholder = fig.add_subplot(gs[2, 1])
    cax_score_placeholder.set_visible(False)  # keeps ax_score width equal to heatmaps

    # Shared color scale across both heatmaps
    shared_lim = max(
        abs(weighted_df.values.max()),
        abs(smoothed_df.values.max()),
        1e-9,
    )

    def _pcolormesh(ax, df, title):
        mesh = ax.pcolormesh(
            df.columns.astype(float).values,
            np.arange(len(df.index)),
            df.values,
            cmap="OrRd",
            vmin=0,
            vmax=shared_lim,
            shading="nearest",
        )
        ax.set_yticks(np.arange(len(df.index)))
        ax.set_yticklabels(df.index, fontsize=8)
        ax.invert_yaxis()  # row 0 (first signal) at top
        ax.set_title(title)
        ax.tick_params(
            labelbottom=False
        )  # hide x tick labels; only bottom panel shows them
        return mesh

    # ── Panel 1: before smoothing ────────────────────────────────────────
    _pcolormesh(ax_raw, weighted_df, "Per-signal score (before smoothing)")

    # ── Panel 2: after smoothing ─────────────────────────────────────────
    mesh = _pcolormesh(
        ax_smooth, smoothed_df, "Per-signal score (after Gaussian smoothing)"
    )

    # Single colorbar spanning both heatmap rows
    fig.colorbar(mesh, cax=cax_combined)

    # ── Panel 3: importance score ─────────────────────────────────────────
    ax_score.plot(
        importance_score.index,
        importance_score.values,
        color="steelblue",
        linewidth=1.2,
    )
    ax_score.fill_between(
        importance_score.index, importance_score.values, alpha=0.15, color="steelblue"
    )
    if threshold is not None:
        ax_score.axhline(
            threshold,
            color="red",
            linewidth=1.0,
            linestyle="--",
            label=f"Threshold ({threshold:.2f})",
        )
    ax_score.set_ylabel("Importance score")
    ax_score.set_title("Summed importance score")
    ax_score.grid(True, alpha=0.3)

    # ── Overlay segments on all panels ───────────────────────────────────
    if segments:
        for seg in segments:
            for ax in (ax_raw, ax_smooth, ax_score):
                ax.axvspan(
                    seg["start_seconds"],
                    seg["end_seconds"],
                    alpha=0.25,
                    color="gold",
                    zorder=3,
                )
        legend_patch = mpatches.Patch(
            color="gold", alpha=0.5, label="Selected segments"
        )
        existing_handles, _ = ax_score.get_legend_handles_labels()
        ax_score.legend(
            handles=existing_handles + [legend_patch], fontsize=8, loc="upper right"
        )

    ax_raw.set_xlim(t0, t1)  # constrain all panels (sharex)

    tick_interval = max(10, int(duration / 40))
    ax_score.xaxis.set_major_locator(MultipleLocator(tick_interval))
    ax_score.set_xlabel("Time (s)")
    plt.setp(ax_score.get_xticklabels(), rotation=45, fontsize=7)

    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    logger.info(f"Heatmap analysis plot saved to {output_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_signal_distributions(
    weighted_df,
    output_path="outputs/signal_distributions.png",
    show_plot=False,
):
    """
    Histogram of non-zero normalized scores per signal, with percentile markers.
    Helps diagnose whether normalization is balanced across signals.

    Args:
        weighted_df: DataFrame after normalize() + apply_weights() — before smoothing
        output_path: path to save PNG
        show_plot: display interactively
    """
    signals = list(weighted_df.index)
    n = len(signals)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows))
    axes = np.array(axes).flatten()

    for i, signal in enumerate(signals):
        ax = axes[i]
        row = weighted_df.loc[signal]
        nonzero = row[row > 0].values

        if len(nonzero) == 0:
            ax.text(
                0.5,
                0.5,
                "No non-zero values",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(signal)
            continue

        ax.hist(nonzero, bins=40, color="steelblue", alpha=0.75, edgecolor="none")

        # Mark percentiles
        for pct, color, ls in [
            (0.50, "orange", "--"),
            (0.75, "tomato", "--"),
            (0.95, "red", "-"),
        ]:
            val = np.quantile(nonzero, pct)
            ax.axvline(
                val,
                color=color,
                linestyle=ls,
                linewidth=1.2,
                label=f"p{int(pct * 100)}={val:.2f}",
            )

        ax.set_title(signal)
        ax.set_xlabel("Score (post-norm × weight)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        # Annotate non-zero coverage
        total = len(row)
        pct_nz = 100 * len(nonzero) / total if total > 0 else 0
        ax.text(
            0.98,
            0.95,
            f"{pct_nz:.1f}% non-zero\nn={len(nonzero)}",
            ha="right",
            va="top",
            fontsize=7,
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7),
        )

    # Hide unused subplots
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        "Normalized signal score distributions (non-zero values only)", fontsize=11
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    logger.info(f"Signal distribution plot saved to {output_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()


# TODO
def event_timeline_visualization(event_timeline):
    """
    Input: event_timeline
    Output: visualization plot of event timeline, x axis = event type, y axis = time, can scroll horizontally
    """


def save_run_plots(
    cv_features: CVFeatures,
    highlights: HighlightSegments,
    debug: ScoreDebugData,
    out_dir: Path,
    prefix: str,
) -> None:
    """Save every plot of one pipeline run into out_dir as {prefix}_*.png."""
    plot_feature_analysis(
        cv_features.to_json(),
        output_path=str(out_dir / f"{prefix}_cv_analysis.png"),
        show_plot=False,
    )
    plot_heatmap_analysis(
        debug.weighted_df,
        debug.smoothed_df,
        debug.importance_score,
        segments=highlights.to_json(),
        output_path=str(out_dir / f"{prefix}_heatmap_analysis.png"),
        show_plot=False,
        threshold=debug.theta,
    )
    plot_signal_distributions(
        debug.weighted_df,
        output_path=str(out_dir / f"{prefix}_signal_distributions.png"),
        show_plot=False,
    )
