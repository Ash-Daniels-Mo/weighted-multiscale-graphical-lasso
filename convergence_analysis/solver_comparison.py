import time
import inspect
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from joblib import Parallel, delayed

from solvers.solver_helpers import build_solver_cache, restrict_solver_cache, pair_differences
from solvers.superiorized_admm import SUP_ADMM_SOLVER
from solvers.admm import ADMM_SOLVER
from solvers.conesta import CONESTA_SOLVER
from simulation.data_generation import generate_graph
from simulation.fit_paths import FIT_MGLASSO_PATH
from simulation.simulation_lambda_selection import level_closest_to


SOLVER_NAMES  = ["ADMM", "Superiorized ADMM", "CONESTA"]
SOLVER_COLORS = {"ADMM": "#1F4E9D", "Superiorized ADMM": "#C8102E", "CONESTA": "#2E8B57"}


def objective_value(beta, lambda1, lambda2, fusion_weights, cache):
    M_beta   = np.matmul(cache["M_stack"], beta.T[:, :, None])[:, :, 0].T
    fidelity = 0.5 * (np.sum(cache["column_norm"]) - 2.0 * np.sum(cache["G"] * beta) + np.sum(beta * M_beta))
    diff     = pair_differences(beta, cache["pair_head"], cache["pair_tail"], cache["tau_map"])
    return fidelity + lambda1 * np.sum(np.abs(beta)) + lambda2 * np.sum(fusion_weights * np.linalg.norm(diff, axis=0))


def starting_point(cache, rho):
    p = cache["p"]
    H = cache["M_stack"] + rho * (cache["linearization"] + 1.0) * np.eye(p - 1)
    return np.linalg.solve(H, cache["G"].T[:, :, None])[:, :, 0].T


def CONVERGENCE_SETTING(p, n, seed, block_settings, stars_settings, weight_settings, scan_settings, path_settings,
                        path_solver, solver_settings, conesta_settings, cluster_count, stars_seed):

    X, adjacency = generate_graph(n, p, block_settings, seed)
    path_inputs  = {key: value for key, value in solver_settings.items() if key in inspect.signature(path_solver).parameters}
    fit          = FIT_MGLASSO_PATH(X, stars_settings, weight_settings, scan_settings, path_settings, path_solver, path_inputs,
                                    stars_seed)
    level        = level_closest_to(fit["levels"], cluster_count)
    lambda1      = fit["lambda1"]
    lambda2      = level["lambda2"]
    weights      = fit["fusion_weights"]

    full_cache                 = build_solver_cache(X)
    cache, restricted_weights  = restrict_solver_cache(full_cache, weights)
    rho                        = n / p
    beta_start                 = starting_point(cache, rho)
    admm_settings              = {key: value for key, value in solver_settings.items() if key not in ("delta", "alpha_sup", "max_backtrack")}
    initial                    = {"beta_init": None, "u_init": None, "v_init": None, "y_init": None, "z_init": None}

    runs = {}

    start  = time.perf_counter()
    result = ADMM_SOLVER(X, lambda1, lambda2, restricted_weights, **admm_settings, rho=rho, cache=cache, **initial, verbose=False)
    runs["ADMM"] = {"seconds": time.perf_counter() - start, **result}

    start  = time.perf_counter()
    result = SUP_ADMM_SOLVER(X, lambda1, lambda2, restricted_weights, **solver_settings, rho=rho, cache=cache, **initial,
                             k_start=0, verbose=False)
    runs["Superiorized ADMM"] = {"seconds": time.perf_counter() - start, **result}

    start  = time.perf_counter()
    result = CONESTA_SOLVER(X, lambda1, lambda2, weights, **conesta_settings, cache=full_cache, beta_init=beta_start)
    runs["CONESTA"] = {"seconds": time.perf_counter() - start, **result}

    for name in SOLVER_NAMES:
        runs[name]["objective"] = objective_value(runs[name]["beta"], lambda1, lambda2, weights, full_cache)

    return {"p": p, "n": n, "lambda1": lambda1, "lambda2": lambda2, "n_clusters": level["n_clusters"], "runs": runs}


def RUN_CONVERGENCE(p_values, ratios, seed, block_settings, stars_settings, weight_settings, scan_settings, path_settings,
                    path_solver, solver_settings, conesta_settings, cluster_count, n_jobs):

    settings = [(p, int(round(ratio * p))) for p in p_values for ratio in ratios]

    results = Parallel(n_jobs=n_jobs)(
        delayed(CONVERGENCE_SETTING)(p, n, seed + n, block_settings, stars_settings, weight_settings, scan_settings,
                                     path_settings, path_solver, solver_settings, conesta_settings, cluster_count, seed)
        for p, n in settings
    )

    for result in results:
        print(f"\n{'='*62}")
        print(f"  p = {result['p']}, n = {result['n']}")
        print(f"{'='*62}")
        print(f"  lambda1 = {result['lambda1']:.6f}, lambda2 = {result['lambda2']:.6f} ({result['n_clusters']} clusters)")
        for name in SOLVER_NAMES:
            run = result["runs"][name]
            print(f"  {name:<18}  iterations = {run['n_iters']:>6}  ({run['stop_reason']})  time = {run['seconds']:.2f} s")

    return results


def CONVERGENCE_TABLE(results):

    rows = []
    for result in sorted(results, key=lambda r: (r["p"], r["n"])):
        row = {("", "p"): result["p"], ("", "n"): result["n"]}
        for name in SOLVER_NAMES:
            row[(name, "Objective value")] = result["runs"][name]["objective"]
            row[(name, "Time (s)")]        = result["runs"][name]["seconds"]
        rows.append(row)
    table = pd.DataFrame(rows)
    table.columns = pd.MultiIndex.from_tuples(table.columns)

    print(f"\n{'='*104}")
    print(f"  Objective function value and time")
    print(f"{'='*104}")
    print(f"  {'':>12}  {'ADMM':^24}  {'Superiorized ADMM':^24}  {'CONESTA':^24}")
    print(f"  {'p':>4}  {'n':>4}  " + "  ".join(f"{'Objective':>13}  {'Time (s)':>9}" for _ in SOLVER_NAMES))
    print(f"  {'-'*100}")
    for row in table.itertuples(index=False):
        values = list(row)
        cells  = "  ".join(f"{values[2 + 2 * k]:>13.4f}  {values[3 + 2 * k]:>9.2f}" for k in range(len(SOLVER_NAMES)))
        print(f"  {values[0]:>4}  {values[1]:>4}  {cells}")
    print(f"  {'-'*100}")

    return table


def settling_iteration(objectives, relative_tolerance):
    objectives = np.asarray(objectives)
    final      = objectives[-1]
    outside    = np.flatnonzero(np.abs(objectives - final) > relative_tolerance * abs(final))
    return int(outside[-1]) + 1 if len(outside) else 0


def PLOT_CONVERGENCE(results, p, title, relative_tolerance, x_margin, save_path):

    rows     = sorted([result for result in results if result["p"] == p], key=lambda r: r["n"])
    largest  = max(np.max(result["runs"][name]["objectives"]) for result in rows for name in SOLVER_NAMES)
    exponent = int(np.floor(np.log10(largest)))
    scale    = 10.0 ** exponent

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, len(rows), figsize=(129 / 25.4, 2.45), dpi=300, squeeze=False)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.1, right=0.985, bottom=0.3, top=0.83, wspace=0.32)

        for column, result in enumerate(rows):
            ax    = axes[0, column]
            x_max = x_margin * max(settling_iteration(result["runs"][name]["objectives"], relative_tolerance)
                                   for name in SOLVER_NAMES)
            for name in SOLVER_NAMES:
                objectives = np.asarray(result["runs"][name]["objectives"])
                iterations = np.arange(len(objectives))
                shown      = iterations <= x_max
                ax.plot(iterations[shown], objectives[shown], color=SOLVER_COLORS[name], linewidth=1.0, label=name)

            ax.set_xlim(0, x_max)
            ax.set_title(f"$n = {result['n']}$", fontsize=8.5, pad=4)
            ax.grid(True, color="#d9d9d9", linewidth=0.4)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value / scale:g}"))
            ax.tick_params(axis="both", labelsize=8, length=2.5, width=0.5, pad=2)
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
            if column == 0:
                ax.set_ylabel(f"$J(\\beta)\\ (\\times 10^{{{exponent}}})$", fontsize=9)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(SOLVER_NAMES), fontsize=8, frameon=False,
                   handlelength=1.8, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
        fig.supxlabel("Iteration", fontsize=9, y=0.12)
        fig.suptitle(title, fontsize=9.5, y=0.99)
        if save_path is not None:
            fig.savefig(save_path)
        plt.show()
