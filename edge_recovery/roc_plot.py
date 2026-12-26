import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker


def roc_points(false_positive_rate, true_positive_rate):

    order = np.lexsort((true_positive_rate, false_positive_rate))
    return np.r_[0.0, false_positive_rate[order], 1.0], np.r_[0.0, true_positive_rate[order], 1.0]


def roc_auc(false_positive_rate, true_positive_rate):

    fpr, tpr = roc_points(false_positive_rate, true_positive_rate)
    return float(np.trapezoid(tpr, fpr))


def mean_roc(curves, fpr_grid):

    interpolated = [np.interp(fpr_grid, *roc_points(fpr, tpr)) for fpr, tpr in curves]
    return np.mean(interpolated, axis=0)


WEIGHTING_COLORS = {"weighted": "#1F4E9D", "equal": "#2E8B57"}


def AUC_TABLE(edge_results, weightings, weighting_labels, fusion_levels):

    rows = []
    for n, result in edge_results.items():
        for weighting in weightings:
            for index, name in enumerate(fusion_levels):
                aucs = [roc_auc(fpr, tpr) for fpr, tpr in result["curves"][weighting][index]]
                rows.append({"n" : n, "method" : weighting_labels[weighting], "level" : name,
                             "lambda2" : result["lambda2_values"][weighting][index],
                             "mean_auc" : float(np.mean(aucs)), "sd_auc" : float(np.std(aucs, ddof=1))})

    table = pd.DataFrame(rows)

    print(f"\n{'='*76}")
    print(f"  AUC (mean and standard deviation over datasets)")
    print(f"{'='*76}")
    print(f"  {'n':>4}  {'method':<18}  {'level':<16}  {'lambda2':>10}  {'mean AUC':>9}  {'sd':>7}")
    print(f"  {'-'*72}")
    for row in table.itertuples():
        print(f"  {row.n:>4}  {row.method:<18}  {row.level:<16}  {row.lambda2:>10.4f}  {row.mean_auc:>9.3f}  {row.sd_auc:>7.3f}")
    print(f"  {'-'*72}")

    return table


def PLOT_ROC(edge_results, sample_sizes, p, weightings, weighting_labels, fusion_levels, save_path):

    fpr_grid    = np.linspace(0.0, 1.0, 201)
    ticks       = [0, 0.25, 0.5, 0.75, 1]
    tick_labels = ["0", "0.25", "0.5", "0.75", "1"]
    height      = 1.85 * len(sample_sizes) + 1.0

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(len(sample_sizes), len(fusion_levels), figsize=(129 / 25.4, height), dpi=300,
                                 sharex=True, sharey=True, squeeze=False)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.17, right=0.97, bottom=0.62 / height + 0.035, top=1 - 0.42 / height, wspace=0.24,
                            hspace=0.28)

        for row, n in enumerate(sample_sizes):
            result = edge_results[n]
            for column, name in enumerate(fusion_levels):
                ax    = axes[row, column]
                boxes = [TextArea("AUC", textprops=dict(fontsize=8))]
                for weighting in weightings:
                    curves = result["curves"][weighting][column]
                    auc    = np.mean([roc_auc(fpr, tpr) for fpr, tpr in curves])
                    ax.plot(fpr_grid, mean_roc(curves, fpr_grid), color=WEIGHTING_COLORS[weighting], lw=1.1,
                            label=weighting_labels[weighting])
                    boxes.append(TextArea(f"{auc:.2f}", textprops=dict(fontsize=8, color=WEIGHTING_COLORS[weighting])))
                ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.7, label="random classifier")
                box = AnchoredOffsetbox(loc="lower right", child=VPacker(children=boxes, align="right", pad=0, sep=1.5),
                                        frameon=True, pad=0.25, borderpad=0.35)
                box.patch.set(facecolor="white", edgecolor="#cccccc", linewidth=0.5, boxstyle="round,pad=0.2")
                ax.add_artist(box)
                if row == 0:
                    ax.set_title(name, fontsize=8.5, pad=4)
                if column == 0:
                    ax.annotate(f"$n = {n}$", xy=(0.08, 0.5), xycoords=("figure fraction", "axes fraction"), rotation=90,
                                ha="center", va="center", fontsize=8.5)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1.02)
                ax.set_xticks(ticks)
                ax.set_xticklabels(tick_labels)
                ax.set_yticks(ticks)
                ax.set_yticklabels(tick_labels)
                ax.tick_params(axis="x", labelbottom=True)
                ax.tick_params(axis="y", labelleft=True)
                ax.grid(alpha=0.25, linewidth=0.4)
                ax.tick_params(axis="both", labelsize=7.5, length=2.5, width=0.5, pad=2)
                for spine in ax.spines.values():
                    spine.set_linewidth(0.6)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False,
                   handlelength=1.8, columnspacing=1.6, bbox_to_anchor=(0.57, 0.0))
        fig.suptitle(f"$p = {p}$", fontsize=9.5, x=0.57, y=1 - 0.06 / height)
        fig.supylabel("True positive rate", fontsize=9, x=0.012)
        fig.supxlabel("False positive rate", fontsize=9, x=0.57, y=0.3 / height)
        if save_path is not None:
            fig.savefig(save_path)
        plt.show()
