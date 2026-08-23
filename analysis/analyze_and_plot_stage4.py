import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr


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
ACCENT_GOLD = "#D8B44A"
GRADIENTS = {
    "neutral": ("#FCFDFD", "#E8EEF2"),
    "blue": ("#F8FBFD", "#DCE9F1"),
    "teal": ("#F8FCFB", "#DCEFEA"),
    "lavender": ("#FBFAFD", "#E9E2F1"),
    "sand": ("#FEFCF8", "#F1E8D6"),
}
DISPLAY_W = 2_062_800
DISPLAY_H = 7_200_000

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
    """Add a restrained academic blue-grey figure background behind transparent axes."""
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
    ax.imshow(
        colors,
        aspect="auto",
        extent=(0, 1, 0, 1),
        transform=ax.transAxes,
        interpolation="bicubic",
        zorder=-20,
    )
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


def bootstrap_ci(values, rng, n=10000):
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975])


def union_mask(intervals, centers):
    mask = np.zeros_like(centers, dtype=bool)
    half_bin = float(np.median(np.diff(centers)) / 2.0)
    for start, end in intervals:
        # A bin is damaged when its depth interval overlaps the annotation.
        mask |= ((centers - half_bin) < end) & ((centers + half_bin) > start)
    return mask


def build_depth_occupancy(annotations, summary):
    edges = np.arange(0.0, 10.151, 0.05)
    centers = (edges[:-1] + edges[1:]) / 2
    rows = []
    matrix = np.full((len(DISTANCES), len(centers)), np.nan)
    for i, distance in enumerate(DISTANCES):
        damaged_masks = []
        observable_masks = []
        for hole in HOLES_CN:
            subset = annotations[(annotations.distance_m == distance) & (annotations.hole == hole)]
            intervals = subset[["depth_start_m", "depth_end_m"]].to_numpy(float)
            damaged_masks.append(union_mask(intervals, centers))
            observed_end = summary.loc[
                (summary.distance_m == distance) & (summary.hole == hole), "observed_end_m"
            ]
            if len(observed_end) != 1:
                raise ValueError(f"Missing observed depth for distance={distance}, hole={hole}")
            observable_masks.append(edges[1:] <= float(observed_end.iloc[0]) + 1e-9)
        damaged_masks = np.asarray(damaged_masks, dtype=bool)
        observable_masks = np.asarray(observable_masks, dtype=bool)
        observable_count = observable_masks.sum(axis=0)
        damaged_count = (damaged_masks & observable_masks).sum(axis=0)
        matrix[i] = np.divide(
            damaged_count,
            observable_count,
            out=np.full(len(centers), np.nan, dtype=float),
            where=observable_count > 0,
        )
        for depth, bin_end, proportion, n_observed, n_damaged in zip(
            centers, edges[1:], matrix[i], observable_count, damaged_count
        ):
            rows.append({
                "distance_m": distance,
                "depth_m": round(depth, 3),
                "depth_bin_end_m": round(bin_end, 3),
                "observable_hole_count": int(n_observed),
                "damaged_hole_count": int(n_damaged),
                "damaged_hole_fraction": proportion,
            })
    pd.DataFrame(rows).to_csv(DATA / "depth_occupancy.csv", index=False, encoding="utf-8-sig")
    return centers, matrix


def figure_annotation_validation(annotations):
    target = "10米\\10m煤柱侧顶孔JPG\\10m煤柱侧顶孔_286_000.jpg"
    subset = annotations[annotations.original_file == target].copy()
    image = plt.imread(ROOT / target)
    h, w = image.shape[:2]

    fig = plt.figure(figsize=(7.1, 5.2))
    grid = fig.add_gridspec(1, 2, width_ratios=[0.82, 1.18], wspace=0.30)
    ax0 = fig.add_subplot(grid[0, 0])
    polish_axes(ax0, GRADIENTS["neutral"])
    ax0.imshow(image)
    image_index = int(subset.image_index.iloc[0])
    for _, row in subset.iterrows():
        local_x = row.x_emu - image_index * DISPLAY_W
        x = local_x / DISPLAY_W * w
        y = row.y_emu / DISPLAY_H * h
        rw = row.w_emu / DISPLAY_W * w
        rh = row.h_emu / DISPLAY_H * h
        ax0.add_patch(Rectangle((x, y), rw, rh, fill=False, lw=1.5, ec="#B74646"))
    ax0.set_xlim(0, w)
    ax0.set_ylim(h, 0)
    ax0.axis("off")
    ax0.set_title("a  Raw strip + recovered boxes", loc="left", fontweight="bold", fontsize=8)

    ax1 = fig.add_subplot(grid[0, 1])
    polish_axes(ax1, GRADIENTS["teal"])
    ten = annotations[annotations.distance_m == 10]
    y_positions = np.arange(len(HOLES_CN))
    for y_pos, hole in zip(y_positions, HOLES_CN):
        intervals = ten[ten.hole == hole][["depth_start_m", "depth_end_m"]].to_numpy(float)
        for start, end in intervals:
            ax1.plot([start, end], [y_pos, y_pos], lw=6.5, color=COLORS[hole], solid_capstyle="butt")
    ax1.set_yticks(y_positions, [HOLE_EN[h] for h in HOLES_CN])
    ax1.set_xlim(0, 9.1)
    ax1.set_xlabel("Borehole depth (m)")
    ax1.set_title("b  Damage intervals at 10 m", loc="left", fontweight="bold", fontsize=8)
    ax1.grid(axis="x", color=GRID, lw=0.55, alpha=0.8)
    ax1.invert_yaxis()
    fig.suptitle("Validation of the manual-annotation extraction", x=0.02, ha="left", fontsize=10.5, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.88)
    save_figure(fig, "Fig1_annotation_validation")


def figure_heatmap(summary):
    pivot = summary.pivot(index="hole", columns="distance_m", values="damage_depth_coverage").reindex(HOLES_CN)[DISTANCES]
    fig, ax = plt.subplots(figsize=(7.1, 3.4))
    polish_axes(ax, GRADIENTS["blue"])
    cmap = LinearSegmentedColormap.from_list("academic_blue", ["#EEF3F6", "#C7D7E2", "#7E9DB2", "#315D8F", "#173B5A"])
    image = ax.imshow(pivot.values * 100, cmap=cmap, aspect="auto", vmin=0, vmax=65, interpolation="nearest")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j] * 100
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=7, color="white" if value > 38 else INK, fontweight="bold")
    ax.set_xticks(np.arange(len(DISTANCES)), DISTANCES)
    ax.set_yticks(np.arange(len(HOLES_CN)), [HOLE_EN[h] for h in HOLES_CN])
    ax.set_xlabel("Distance ahead of the face (m)")
    ax.set_title("Damage-depth coverage by distance and borehole position", loc="left", fontweight="bold", color=INK, fontsize=9.5)
    colorbar = fig.colorbar(image, ax=ax, pad=0.02, fraction=0.035)
    colorbar.set_label("Annotated borehole length (%)")
    colorbar.outline.set_linewidth(0.5)
    colorbar.outline.set_edgecolor(GRID)
    save_figure(fig, "Fig2_damage_coverage_heatmap")


def figure_distance_profile(summary, rng):
    stats = []
    for distance in DISTANCES:
        values = summary.loc[summary.distance_m == distance, "damage_depth_coverage"].to_numpy(float)
        low, high = bootstrap_ci(values, rng)
        stats.append((distance, values.mean(), low, high))
    stats = pd.DataFrame(stats, columns=["distance_m", "mean", "ci_low", "ci_high"])
    far = summary[summary.distance_m.isin([100, 200, 300])].damage_depth_coverage.to_numpy(float)
    far_low, far_high = bootstrap_ci(far, rng)
    far_mean = far.mean()

    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    polish_axes(ax, GRADIENTS["lavender"])
    ax.axhspan(far_low * 100, far_high * 100, color="#9DAFBC", alpha=0.22, lw=0)
    ax.axhline(far_mean * 100, color="#657581", ls="--", lw=1.0, label="Far-field mean (100-300 m)")
    ax.axvspan(50, 60, color=ACCENT_GOLD, alpha=0.18, lw=0, label="Candidate transition zone")
    yerr = np.vstack(((stats["mean"] - stats["ci_low"]) * 100, (stats["ci_high"] - stats["mean"]) * 100))
    ax.errorbar(stats.distance_m, stats["mean"] * 100, yerr=yerr, color=ACCENT_BLUE, marker="o", ms=4.5, lw=1.7, capsize=2.5, mec="white", mew=0.5)
    # All observed distances are strictly positive; log spacing prevents 10-300 m from collapsing.
    ax.set_xscale("log")
    ax.set_xticks(DISTANCES, DISTANCES)
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel("Distance ahead of the face (m; log scale)")
    ax.set_ylabel("Mean damage-depth coverage (%)")
    ax.set_ylim(0, 65)
    ax.set_title("Spatial profile of manually annotated surrounding-rock damage", loc="left", fontweight="bold", color=INK, fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.55, alpha=0.8)
    ax.legend(loc="upper right", fontsize=7)
    save_figure(fig, "Fig3_distance_profile")

    stats["far_field_mean"] = far_mean
    stats["far_field_ci_low"] = far_low
    stats["far_field_ci_high"] = far_high
    stats.to_csv(DATA / "distance_profile_statistics.csv", index=False, encoding="utf-8-sig")


def figure_depth_distance(centers, matrix):
    fig, ax = plt.subplots(figsize=(7.1, 4.1))
    polish_axes(ax, GRADIENTS["sand"])
    cmap = LinearSegmentedColormap.from_list("academic_depth", ["#F2F7F6", "#D5E8E4", "#A6CDC7", "#5C9FA0", "#286C78"])
    cmap.set_bad("#E6E9EC")
    image = ax.imshow(
        np.ma.masked_invalid(matrix),
        cmap=cmap,
        aspect="auto",
        vmin=0,
        vmax=1,
        extent=[centers[0], centers[-1], len(DISTANCES) - 0.5, -0.5],
        interpolation="nearest",
    )
    ax.set_yticks(np.arange(len(DISTANCES)), DISTANCES)
    ax.set_xlabel("Borehole depth (m)")
    ax.set_ylabel("Distance ahead of the face (m)")
    ax.set_title("Depth-resolved prevalence of manually annotated intervals", loc="left", fontweight="bold", color=INK, fontsize=9.5)
    colorbar = fig.colorbar(image, ax=ax, pad=0.02, fraction=0.035)
    colorbar.set_label("Fraction of observable borehole positions")
    colorbar.outline.set_linewidth(0.5)
    colorbar.outline.set_edgecolor(GRID)
    save_figure(fig, "Fig4_depth_distance_prevalence")


def figure_hole_trajectories(summary):
    fig, ax = plt.subplots(figsize=(7.1, 4.0))
    polish_axes(ax, GRADIENTS["teal"])
    for hole in HOLES_CN:
        subset = summary[summary.hole == hole].sort_values("distance_m")
        ax.plot(subset.distance_m, subset.damage_depth_coverage * 100, marker="o", ms=3.8, lw=1.45, color=COLORS[hole], markeredgecolor="white", markeredgewidth=0.45, label=HOLE_EN[hole])
    ax.axvspan(50, 60, color=ACCENT_GOLD, alpha=0.16, lw=0)
    # All observed distances are strictly positive; log spacing prevents 10-300 m from collapsing.
    ax.set_xscale("log")
    ax.set_xticks(DISTANCES, DISTANCES)
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel("Distance ahead of the face (m; log scale)")
    ax.set_ylabel("Damage-depth coverage (%)")
    ax.set_ylim(0, 70)
    ax.set_title("Position-specific damage trajectories", loc="left", fontweight="bold", color=INK, fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.55, alpha=0.8)
    ax.legend(ncol=2, fontsize=7, loc="upper right")
    save_figure(fig, "Fig5_position_trajectories")


def write_statistics(summary):
    rows = []
    for hole in HOLES_CN:
        subset = summary[summary.hole == hole].sort_values("distance_m")
        rho, p = spearmanr(subset.distance_m, subset.damage_depth_coverage)
        rows.append({"hole": hole, "hole_en": HOLE_EN[hole], "spearman_rho": rho, "exploratory_p": p})
    pd.DataFrame(rows).to_csv(DATA / "position_trend_statistics.csv", index=False, encoding="utf-8-sig")


def main():
    annotations = pd.read_csv(DATA / "manual_annotations.csv")
    summary = pd.read_csv(DATA / "hole_damage_summary.csv")
    rng = np.random.default_rng(20260818)
    centers, matrix = build_depth_occupancy(annotations, summary)
    figure_annotation_validation(annotations)
    figure_heatmap(summary)
    figure_distance_profile(summary, rng)
    figure_depth_distance(centers, matrix)
    figure_hole_trajectories(summary)
    write_statistics(summary)
    print(f"figures={len(list(FIG.glob('*.png')))} png; rows={len(summary)} holes; boxes={len(annotations)}")


if __name__ == "__main__":
    main()
