import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FixedLocator, LogFormatterMathtext
from joblib import Parallel, delayed

from solvers.solver_helpers import build_solver_cache, restrict_solver_cache
from path_algorithm.mglasso_path import iteration_counter
from simulation.data_generation import generate_graph
from simulation.fit_paths import FIT_MGLASSO_PATHS
from simulation.simulation_lambda_selection import level_closest_to


WEIGHTING_COLORS = {"weighted": "#1F4E9D", "equal": "#2E8B57"}


def relative_gap(objectives):
    objectives = np.asarray(objectives)
    final      = objectives[-1]
    return (objectives - final) / abs(final)


def settling_iteration(objectives, relative_tolerance):
    gap     = np.abs(relative_gap(objectives))
    outside = np.flatnonzero(gap > relative_tolerance)
    return int(outside[-1]) + 1 if len(outside) else 0


def WEIGHT_COMPARISON_SETTING(p, n, seed, weightings, block_settings, stars_settings, weight_settings, scan_settings,
                              path_settings, solver, solver_settings, cluster_count, stars_seed):

    X, adjacency = generate_graph(n, p, block_settings, seed)
    fits         = FIT_MGLASSO_PATHS(X, weightings, stars_settings, weight_settings, scan_settings, path_settings,
                                     solver, solver_settings, stars_seed)
    full_cache   = build_solver_cache(X)
    runs         = {}

    for weighting in weightings:
        fit                        = fits[weighting]
        level                      = level_closest_to(fit["levels"], cluster_count)
        cache, restricted_weights  = restrict_solver_cache(full_cache, fit["fusion_weights"])

        start  = time.perf_counter()
        result = solver(X, fit["lambda1"], level["lambda2"], restricted_weights, **solver_settings, rho=n / p,
                        cache=cache, beta_init=None, u_init=None, v_init=None, y_init=None, z_init=None,
                        **iteration_counter(solver, 0), verbose=False)
        runs[weighting] = {"seconds"    : time.perf_counter() - start,
                           "lambda2"    : level["lambda2"],
                           "n_clusters" : int(level["n_clusters"]),
                           "pairs"      : int(np.sum(fit["fusion_weights"] > 0.0)),
                           **result}

    return {"p": p, "n": n, "lambda1": fits[weightings[0]]["lambda1"], "runs": runs}


def RUN_WEIGHT_COMPARISON(p_values, ratios, seed, weightings, weighting_labels, block_settings, stars_settings,
                          weight_settings, scan_settings, path_settings, solver, solver_settings, cluster_count, n_jobs):

    settings = [(p, int(round(ratio * p))) for p in p_values for ratio in ratios]

    results = Parallel(n_jobs=n_jobs)(
        delayed(WEIGHT_COMPARISON_SETTING)(p, n, seed + n, weightings, block_settings, stars_settings, weight_settings,
                                           scan_settings, path_settings, solver, solver_settings, cluster_count, seed)
        for p, n in settings
    )

    for result in results:
        print(f"\n{'='*62}")
        print(f"  p = {result['p']}, n = {result['n']}")
        print(f"{'='*62}")
        print(f"  lambda1 = {result['lambda1']:.6f}")
        for weighting in weightings:
            run = result["runs"][weighting]
            print(f"  {weighting_labels[weighting]:<18}  pairs = {run['pairs']:>6}  lambda2 = {run['lambda2']:.6f}"
                  f" ({run['n_clusters']} clusters)")
            print(f"  {'':<18}  iterations = {run['n_iters']:>6}  ({run['stop_reason']})  time = {run['seconds']:.2f} s")

    return results


def WEIGHT_COMPARISON_TABLE(results, weightings, weighting_labels):

    rows = []
    for result in sorted(results, key=lambda r: (r["p"], r["n"])):
        row = {("", "p"): result["p"], ("", "n"): result["n"]}
        for weighting in weightings:
            row[(weighting_labels[weighting], "Iterations")] = result["runs"][weighting]["n_iters"]
            row[(weighting_labels[weighting], "Time (s)")]   = result["runs"][weighting]["seconds"]
        rows.append(row)
    table = pd.DataFrame(rows)
    table.columns = pd.MultiIndex.from_tuples(table.columns)

    print(f"\n{'='*66}")
    print(f"  Iterations and time")
    print(f"{'='*66}")
    print(f"  {'':>12}  " + "  ".join(f"{weighting_labels[weighting]:^22}" for weighting in weightings))
    print(f"  {'p':>4}  {'n':>4}  " + "  ".join(f"{'Iterations':>11}  {'Time (s)':>9}" for _ in weightings))
    print(f"  {'-'*62}")
    for row in table.itertuples(index=False):
        values = list(row)
        cells  = "  ".join(f"{values[2 + 2 * k]:>11}  {values[3 + 2 * k]:>9.2f}" for k in range(len(weightings)))
        print(f"  {values[0]:>4}  {values[1]:>4}  {cells}")
    print(f"  {'-'*62}")

    return table


def PLOT_WEIGHT_COMPARISON(results, p, title, weightings, weighting_labels, relative_tolerance, x_margin, save_path):

    rows = sorted([result for result in results if result["p"] == p], key=lambda r: r["n"])

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, len(rows), figsize=(129 / 25.4, 2.45), dpi=300, squeeze=False)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.13, right=0.985, bottom=0.3, top=0.83, wspace=0.34)

        x_max     = 0.0
        exponents = []
        for result in rows:
            for weighting in weightings:
                run     = result["runs"][weighting]
                seconds = run["seconds"] / max(len(run["objectives"]) - 1, 1)
                x_max   = max(x_max, x_margin * seconds * settling_iteration(run["objectives"], relative_tolerance))
                gap     = np.abs(relative_gap(run["objectives"]))[:-1]
                gap     = gap[gap > 0]
                exponents.extend([np.floor(np.log10(gap.min())), np.ceil(np.log10(gap.max()))])
        y_low, y_high = int(min(exponents)), int(max(exponents))

        for column, result in enumerate(rows):
            ax = axes[0, column]
            for weighting in weightings:
                run     = result["runs"][weighting]
                seconds = run["seconds"] / max(len(run["objectives"]) - 1, 1)
                gap     = np.abs(relative_gap(run["objectives"]))[:-1]
                times   = np.arange(len(gap)) * seconds
                ax.plot(times, gap, color=WEIGHTING_COLORS[weighting], linewidth=1.0, label=weighting_labels[weighting])

            ax.set_yscale("log")
            ax.set_xlim(0, x_max)
            ax.set_ylim(10.0 ** (y_low - 0.3), 10.0 ** (y_high + 0.3))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_locator(FixedLocator([10.0 ** exponent for exponent in range(-1, y_low - 1, -2)]))
            ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.set_title(f"$n = {result['n']}$", fontsize=8.5, pad=4)
            ax.grid(True, color="#d9d9d9", linewidth=0.4)
            ax.tick_params(axis="both", labelsize=8, length=2.5, width=0.5, pad=2)
            ax.tick_params(axis="y", which="minor", length=1.5, width=0.4)
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
            if column == 0:
                ax.set_ylabel("Relative gap", fontsize=9)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(weightings), fontsize=8, frameon=False,
                   handlelength=1.8, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
        fig.supxlabel("Time (s)", fontsize=9, y=0.12)
        fig.suptitle(title, fontsize=9.5, y=0.99)
        if save_path is not None:
            fig.savefig(save_path)
        plt.show()
