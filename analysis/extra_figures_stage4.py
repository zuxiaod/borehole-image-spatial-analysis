from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis"
FIG = DATA / "figures_stage4"
FIG.mkdir(exist_ok=True)

DISTANCES = [10, 20, 30, 40, 50, 60, 100, 200, 300]
HOLES_CN = ["顶中孔", "工帮侧顶孔", "工帮孔", "煤柱侧顶孔", "煤柱帮孔"]
HOLE_EN = {
    "顶中孔": "Roof center",
    "工帮侧顶孔": "Solid-coal-side shoulder",
    "工帮孔": "Solid-coal-side rib",
    "煤柱侧顶孔": "Pillar-side shoulder",
    "煤柱帮孔": "Pillar-side rib",
}
COLORS = {
    "顶中孔": "#3B6EA8",
    "工帮侧顶孔": "#55A6A6",
    "工帮孔": "#6A9F58",
    "煤柱侧顶孔": "#D8B44A",
    "煤柱帮孔": "#C95C5C",
}
INK = "#253746"
GRID = "#C9D3DB"
ACCENT_BLUE = "#315D8F"
ACCENT_ORANGE = "#C97832"
ACCENT_GOLD = "#D8B44A"
GRADIENTS = {
    "blue": ("#F8FBFD", "#DCE9F1"),
    "teal": ("#F8FCFB", "#DCEFEA"),
    "lavender": ("#FBFAFD", "#E9E2F1"),
    "sand": ("#FEFCF8", "#F1E8D6"),
    "rose": ("#FDF9F9", "#F1E0E0"),
}

mpl.rcParams.update({
    "font.family": ["Times New Roman", "Arial", "serif"],
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": (1, 1, 1, 0),
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})


def save_figure(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(FIG / f"{name}.tiff", dpi=600, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def add_gradient_background(fig, top="#F8FBFD", bottom="#E8F0F5"):
    bg = fig.add_axes([0, 0, 1, 1], zorder=-20)
    top_rgb = np.array(mpl.colors.to_rgb(top))
    bottom_rgb = np.array(mpl.colors.to_rgb(bottom))
    gradient = np.linspace(0, 1, 512)[:, None, None]
    colors = top_rgb[None, None, :] * (1 - gradient) + bottom_rgb[None, None, :] * gradient
    colors = np.repeat(colors, 4, axis=1)
    bg.imshow(colors, aspect="auto", extent=[0, 1, 0, 1], transform=bg.transAxes)
    bg.axis("off")


def add_axes_gradient(ax, top="#F8FBFD", bottom="#DCE9F1"):
    """Fill only the XY data rectangle with a restrained vertical gradient."""
    top_rgb = np.array(mpl.colors.to_rgb(top))
    bottom_rgb = np.array(mpl.colors.to_rgb(bottom))
    gradient = np.linspace(0, 1, 512)[:, None, None]
    colors = top_rgb[None, None, :] * (1 - gradient) + bottom_rgb[None, None, :] * gradient
    colors = np.repeat(colors, 4, axis=1)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    autoscale = ax.get_autoscale_on()
    ax.set_autoscale_on(False)
    ax.imshow(colors, aspect="auto", extent=(0, 1, 0, 1), transform=ax.transAxes,
              interpolation="bicubic", zorder=-20)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_autoscale_on(autoscale)


def polish_axes(ax, gradient=None):
    ax.set_facecolor((1, 1, 1, 0))
    add_axes_gradient(ax, *(gradient or GRADIENTS["blue"]))
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.8)
    ax.tick_params(width=0.7, length=3.5, colors=INK)


def bootstrap_mean_ci(values, rng, n_boot=10000):
    """Descriptive percentile CI; observations are not assumed spatially independent."""
    values = np.asarray(values, dtype=float)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return np.quantile(draws, [0.025, 0.975])


def near_far_bootstrap_statistics(summary, seed=20260818, n_boot=100000):
    """Return descriptive hole-level and distance-cluster bootstrap intervals."""
    rng = np.random.default_rng(seed)
    near_distances = [10, 20, 30, 40, 50]
    far_distances = [100, 200, 300]
    near = summary[summary.distance_m.isin(near_distances)].damage_depth_coverage.to_numpy(float) * 100
    far = summary[summary.distance_m.isin(far_distances)].damage_depth_coverage.to_numpy(float) * 100
    hole_draws = (
        rng.choice(near, size=(n_boot, len(near)), replace=True).mean(axis=1)
        - rng.choice(far, size=(n_boot, len(far)), replace=True).mean(axis=1)
    )

    near_clusters = np.asarray([
        summary.loc[summary.distance_m == distance, "damage_depth_coverage"].mean() * 100
        for distance in near_distances
    ])
    far_clusters = np.asarray([
        summary.loc[summary.distance_m == distance, "damage_depth_coverage"].mean() * 100
        for distance in far_distances
    ])
    cluster_draws = (
        rng.choice(near_clusters, size=(n_boot, len(near_clusters)), replace=True).mean(axis=1)
        - rng.choice(far_clusters, size=(n_boot, len(far_clusters)), replace=True).mean(axis=1)
    )
    hole_low, hole_high = np.quantile(hole_draws, [0.025, 0.975])
    cluster_low, cluster_high = np.quantile(cluster_draws, [0.025, 0.975])
    return {
        "near_n_holes": len(near),
        "far_n_holes": len(far),
        "near_mean_pct": near.mean(),
        "far_mean_pct": far.mean(),
        "difference_pct_points": near.mean() - far.mean(),
        "hole_bootstrap_ci_low": hole_low,
        "hole_bootstrap_ci_high": hole_high,
        "distance_cluster_ci_low": cluster_low,
        "distance_cluster_ci_high": cluster_high,
        "bootstrap_seed": seed,
        "n_boot": n_boot,
    }


def style_grid(ax, axis="y", gradient=None):
    polish_axes(ax, gradient)
    ax.grid(axis=axis, color=GRID, lw=0.55, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)


def figure_distance_distributions(summary, rng):
    """Five borehole-position observations at each face-ahead distance."""
    positions = np.arange(len(DISTANCES))
    grouped = [
        summary.loc[summary.distance_m == distance, "damage_depth_coverage"].to_numpy(float) * 100
        for distance in DISTANCES
    ]

    fig, ax = plt.subplots(figsize=(7.1, 4.1))
    boxes = ax.boxplot(
        grouped,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222222", "lw": 1.2},
        whiskerprops={"color": "#777777", "lw": 0.9},
        capprops={"color": "#777777", "lw": 0.9},
        boxprops={"edgecolor": "#777777", "lw": 0.9},
    )
    for patch in boxes["boxes"]:
        patch.set_facecolor("#E2E8ED")
        patch.set_alpha(0.72)

    offsets = dict(zip(HOLES_CN, np.linspace(-0.18, 0.18, len(HOLES_CN))))
    for hole in HOLES_CN:
        subset = summary[summary.hole == hole].set_index("distance_m").reindex(DISTANCES)
        ax.scatter(
            positions + offsets[hole],
            subset.damage_depth_coverage.to_numpy(float) * 100,
            s=23,
            color=COLORS[hole],
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
            label=HOLE_EN[hole],
        )

    means, lows, highs = [], [], []
    for values in grouped:
        lo, hi = bootstrap_mean_ci(values, rng)
        means.append(values.mean())
        lows.append(lo)
        highs.append(hi)
    means = np.asarray(means)
    lows = np.asarray(lows)
    highs = np.asarray(highs)
    ax.errorbar(
        positions,
        means,
        yerr=np.vstack((means - lows, highs - means)),
        fmt="D",
        ms=4.0,
        color="#111111",
        mfc="white",
        mew=1.0,
        lw=1.1,
        capsize=2.5,
        zorder=5,
        label="Mean and descriptive 95% bootstrap interval",
    )
    ax.axvspan(3.5, 5.5, color=ACCENT_GOLD, alpha=0.16, lw=0)
    ax.set_xticks(positions, DISTANCES)
    ax.set_xlabel("Distance ahead of the face (m)")
    ax.set_ylabel("Damage-depth coverage (%)")
    ax.set_ylim(0, 72)
    ax.set_title("Distribution across five borehole positions at each distance", loc="left", fontweight="bold", fontsize=9.5)
    style_grid(ax, gradient=GRADIENTS["sand"])
    ax.legend(ncol=3, fontsize=6.7, loc="upper right", handletextpad=0.4, columnspacing=0.9)
    save_figure(fig, "Fig6_distance_distributions")


def ecdf(values):
    values = np.sort(np.asarray(values, dtype=float))
    return values, np.arange(1, len(values) + 1) / len(values)


def figure_near_far(summary, rng, near_far_stats):
    """Exploratory near/far comparison; the 60 m candidate transition is excluded."""
    near = summary[summary.distance_m.isin([10, 20, 30, 40, 50])].damage_depth_coverage.to_numpy(float) * 100
    far = summary[summary.distance_m.isin([100, 200, 300])].damage_depth_coverage.to_numpy(float) * 100
    groups = [near, far]
    labels = ["Near field\n10-50 m", "Far field\n100-300 m"]
    group_colors = [ACCENT_ORANGE, "#5B7DB1"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.7), gridspec_kw={"width_ratios": [0.92, 1.08]})
    ax = axes[0]
    violins = ax.violinplot(groups, positions=[0, 1], widths=0.72, showextrema=False)
    for body, color in zip(violins["bodies"], group_colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.18)
    box = ax.boxplot(
        groups,
        positions=[0, 1],
        widths=0.25,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "lw": 1.2},
        whiskerprops={"color": "#555555", "lw": 0.9},
        capprops={"color": "#555555", "lw": 0.9},
        boxprops={"color": "#555555", "lw": 0.9},
    )
    for patch in box["boxes"]:
        patch.set_facecolor("white")
    for i, (values, color) in enumerate(zip(groups, group_colors)):
        jitter = rng.uniform(-0.13, 0.13, size=len(values))
        ax.scatter(i + jitter, values, s=17, color=color, alpha=0.72, edgecolor="white", linewidth=0.35, zorder=3)
        lo, hi = bootstrap_mean_ci(values, rng)
        ax.errorbar(i, values.mean(), yerr=[[values.mean() - lo], [hi - values.mean()]], fmt="D", color="#111111", mfc="white", ms=4, capsize=2.5, zorder=5)
    ax.set_xticks([0, 1], labels)
    ax.set_ylabel("Damage-depth coverage (%)")
    ax.set_ylim(0, 72)
    ax.set_title("a  Observed distributions", loc="left", fontweight="bold", fontsize=9.5)
    style_grid(ax, gradient=GRADIENTS["teal"])

    ax = axes[1]
    for values, label, color in zip(groups, ["Near field (n=25 holes)", "Far field (n=15 holes)"], group_colors):
        x, y = ecdf(values)
        ax.step(x, y, where="post", color=color, lw=2.0, label=label)
    ax.set_xlabel("Damage-depth coverage (%)")
    ax.set_ylabel("Empirical cumulative fraction")
    ax.set_xlim(0, 70)
    ax.set_ylim(0, 1.02)
    ax.set_title("b  Empirical cumulative distributions", loc="left", fontweight="bold", fontsize=9.5)
    style_grid(ax, axis="both", gradient=GRADIENTS["lavender"])
    ax.legend(loc="lower right", fontsize=7)

    difference = near_far_stats["difference_pct_points"]
    fig.suptitle(
        "Exploratory near- versus far-field comparison\n"
        f"Mean difference = {difference:.1f} points; distance-cluster 95% interval "
        f"{near_far_stats['distance_cluster_ci_low']:.1f} to {near_far_stats['distance_cluster_ci_high']:.1f}",
        x=0.02,
        ha="left",
        fontsize=9.6,
        fontweight="bold",
    )
    fig.subplots_adjust(top=0.78, wspace=0.32)
    save_figure(fig, "Fig7_near_far_exploratory")


def figure_position_rank(summary, rng):
    stats = []
    for hole in HOLES_CN:
        values = summary.loc[summary.hole == hole, "damage_depth_coverage"].to_numpy(float) * 100
        lo, hi = bootstrap_mean_ci(values, rng)
        stats.append({"hole": hole, "mean": values.mean(), "low": lo, "high": hi, "values": values})
    stats.sort(key=lambda row: row["mean"])

    fig, ax = plt.subplots(figsize=(7.1, 3.7))
    for y, row in enumerate(stats):
        jitter = rng.uniform(-0.09, 0.09, size=len(row["values"]))
        ax.scatter(row["values"], y + jitter, s=14, color=COLORS[row["hole"]], alpha=0.36, linewidth=0, zorder=2)
        ax.plot([row["low"], row["high"]], [y, y], color=COLORS[row["hole"]], lw=2.4, zorder=3)
        ax.scatter(row["mean"], y, marker="D", s=36, color=COLORS[row["hole"]], edgecolor="white", linewidth=0.7, zorder=4)
        ax.text(row["high"] + 0.8, y, f"{row['mean']:.1f}%", va="center", fontsize=7)
    ax.set_yticks(np.arange(len(stats)), [HOLE_EN[row["hole"]] for row in stats])
    ax.set_xlabel("Damage-depth coverage (%)")
    ax.set_xlim(0, 55)
    ax.set_title("Borehole-position ranking across nine face-ahead distances", loc="left", fontweight="bold", fontsize=9.5)
    style_grid(ax, axis="x", gradient=GRADIENTS["teal"])
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#777777", alpha=0.45, markersize=4, label="Individual distance"),
        Line2D([0], [0], marker="D", color="#333333", markerfacecolor="#333333", markersize=4.5, label="Mean"),
        Line2D([0], [0], color="#333333", lw=2.2, label="Descriptive 95% bootstrap interval"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=7)
    save_figure(fig, "Fig8_position_rank")


def figure_interval_morphology(summary, annotations, rng):
    per_hole = (
        annotations.groupby(["distance_m", "hole"], as_index=False)
        .agg(
            median_marked_interval_m=("depth_length_m", "median"),
            mean_marked_interval_m=("depth_length_m", "mean"),
            max_marked_interval_m=("depth_length_m", "max"),
        )
        .merge(summary, on=["distance_m", "hole"], how="right", validate="one_to_one")
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.65), gridspec_kw={"width_ratios": [1.0, 1.0]})
    ax = axes[0]
    for hole in HOLES_CN:
        subset = per_hole[per_hole.hole == hole]
        ax.scatter(
            subset.n_boxes,
            subset.damage_interval_length_m,
            s=28,
            color=COLORS[hole],
            edgecolor="white",
            linewidth=0.5,
            alpha=0.82,
            label=HOLE_EN[hole],
        )
    ax.set_xlabel("Number of manual damage marks per borehole")
    ax.set_ylabel("Union length of marked damage (m)")
    ax.set_xlim(0.5, 7.5)
    ax.set_ylim(0, 5.5)
    ax.set_title("a  Fragment count versus total marked length", loc="left", fontweight="bold", fontsize=9.5)
    style_grid(ax, axis="both", gradient=GRADIENTS["rose"])

    ax = axes[1]
    values = [
        per_hole.loc[per_hole.hole == hole, "median_marked_interval_m"].dropna().to_numpy(float)
        for hole in HOLES_CN
    ]
    positions = np.arange(len(HOLES_CN))
    box = ax.boxplot(
        values,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "lw": 1.1},
        whiskerprops={"color": "#777777", "lw": 0.9},
        capprops={"color": "#777777", "lw": 0.9},
        boxprops={"color": "#777777", "lw": 0.9},
    )
    for patch, hole in zip(box["boxes"], HOLES_CN):
        patch.set_facecolor(COLORS[hole])
        patch.set_alpha(0.25)
    for x, (hole, vals) in enumerate(zip(HOLES_CN, values)):
        jitter = rng.uniform(-0.13, 0.13, size=len(vals))
        ax.scatter(x + jitter, vals, s=14, color=COLORS[hole], alpha=0.65, edgecolor="white", linewidth=0.3)
    short_labels = [
        "Roof\ncenter",
        "Solid-coal\nshoulder",
        "Solid-coal\nrib",
        "Pillar\nshoulder",
        "Pillar\nrib",
    ]
    ax.set_xticks(positions, short_labels, rotation=0, ha="center", fontsize=6.2)
    ax.set_ylabel("Median mark length within each borehole (m)")
    ax.set_ylim(0, 1.8)
    ax.set_title("b  Within-borehole mark-length distribution", loc="left", fontweight="bold", fontsize=9.5)
    style_grid(ax, gradient=GRADIENTS["blue"])
    fig.suptitle("Morphology of manually delineated damage intervals", x=0.02, ha="left", fontsize=10.5, fontweight="bold")
    fig.subplots_adjust(top=0.82, wspace=0.34, bottom=0.25)
    save_figure(fig, "Fig9_interval_morphology")
    return per_hole


def figure_distance_variability(summary):
    rows = []
    for distance in DISTANCES:
        values = summary.loc[summary.distance_m == distance, "damage_depth_coverage"].to_numpy(float) * 100
        rows.append({
            "distance_m": distance,
            "mean_pct": values.mean(),
            "sd_pct_points": values.std(ddof=1),
            "cv": values.std(ddof=1) / values.mean(),
            "min_pct": values.min(),
            "max_pct": values.max(),
        })
    stats = pd.DataFrame(rows)
    x = np.arange(len(stats))

    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.6), sharex=True, gridspec_kw={"hspace": 0.16})
    ax = axes[0]
    ax.errorbar(x, stats.mean_pct, yerr=stats.sd_pct_points, fmt="o-", color=ACCENT_BLUE, ms=4.2, lw=1.7, capsize=2.5, mec="white", mew=0.5)
    ax.fill_between(x, stats.min_pct, stats.max_pct, color="#6D8EAA", alpha=0.15, label="Observed range across five positions")
    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(0, 70)
    ax.set_title("a  Mean +/- SD and observed range", loc="left", fontweight="bold", fontsize=9.5)
    style_grid(ax, gradient=GRADIENTS["sand"])
    ax.legend(loc="upper right", fontsize=7)

    ax = axes[1]
    bar_colors = [ACCENT_ORANGE if distance <= 50 else ACCENT_GOLD if distance == 60 else "#5B7DB1" for distance in DISTANCES]
    ax.bar(x, stats.cv, width=0.62, color=bar_colors, alpha=0.74, edgecolor="white", linewidth=0.45)
    ax.set_xticks(x, DISTANCES)
    ax.set_xlabel("Distance ahead of the face (m)")
    ax.set_ylabel("Coefficient of variation")
    ax.set_ylim(0, max(0.8, stats.cv.max() * 1.18))
    ax.set_title("b  Relative variability among borehole positions", loc="left", fontweight="bold", fontsize=9.5)
    style_grid(ax, gradient=GRADIENTS["lavender"])
    fig.suptitle("Distance-dependent spatial heterogeneity of annotated damage", x=0.02, ha="left", fontsize=10.5, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.87)
    save_figure(fig, "Fig10_distance_variability")
    return stats


def write_statistics(summary, per_hole, variability, near_far_stats):
    position_rows = []
    for hole in HOLES_CN:
        values = summary.loc[summary.hole == hole, "damage_depth_coverage"].to_numpy(float) * 100
        position_rows.append({
            "section": "position",
            "group": hole,
            "n_holes": len(values),
            "mean_coverage_pct": values.mean(),
            "sd_coverage_pct_points": values.std(ddof=1),
        })
    position = pd.DataFrame(position_rows)
    variability_out = variability.copy()
    variability_out.insert(0, "section", "distance")
    variability_out.insert(1, "group", variability_out.distance_m.astype(str) + " m")
    variability_out["n_holes"] = 5
    combined = pd.concat([position, variability_out], ignore_index=True, sort=False)
    combined.to_csv(DATA / "extra_figure_statistics.csv", index=False, encoding="utf-8-sig")
    per_hole.to_csv(DATA / "interval_morphology_by_hole.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([near_far_stats]).to_csv(DATA / "near_far_statistics.csv", index=False, encoding="utf-8-sig")


def main():
    annotations = pd.read_csv(DATA / "manual_annotations.csv")
    summary = pd.read_csv(DATA / "hole_damage_summary.csv")
    required = {(distance, hole) for distance in DISTANCES for hole in HOLES_CN}
    observed = set(zip(summary.distance_m, summary.hole))
    if observed != required:
        raise ValueError(f"Expected 45 distance-position units; missing={required - observed}, extra={observed - required}")

    rng = np.random.default_rng(20260818)
    near_far_stats = near_far_bootstrap_statistics(summary)
    figure_distance_distributions(summary, rng)
    figure_near_far(summary, rng, near_far_stats)
    figure_position_rank(summary, rng)
    per_hole = figure_interval_morphology(summary, annotations, rng)
    variability = figure_distance_variability(summary)
    write_statistics(summary, per_hole, variability, near_far_stats)
    print("Generated Fig6-Fig10 in PNG/SVG/PDF/TIFF; statistical unit = one borehole at one distance.")


if __name__ == "__main__":
    main()
