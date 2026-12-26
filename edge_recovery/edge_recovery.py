import numpy as np
from joblib import Parallel, delayed

from solvers.solver_helpers import build_solver_cache, restrict_solver_cache
from path_algorithm.mglasso_path import iteration_counter, SOLVE_PATH_STEP
from path_algorithm.edge_set import extract_adjacency
from simulation.data_generation import generate_graph
from simulation.simulation_lambda_selection import lambda1_grid, lambda2_at_cluster_count
from simulation.fit_paths import FIT_MGLASSO_PATHS


def EDGE_RECOVERY_CURVE(X, true_adjacency, fusion_weights, lambda1_values, lambda2, solver, solver_settings):

    n, p                  = X.shape
    settings              = {**solver_settings, "rho": n / p}
    cache, weights        = restrict_solver_cache(build_solver_cache(X), fusion_weights)
    upper                 = np.triu_indices(p, k=1)
    truth                 = true_adjacency[upper] > 0
    true_positive_rate    = []
    false_positive_rate   = []
    state                 = None

    for lambda1 in lambda1_values:
        if state is None:
            state = solver(X, lambda1, lambda2, weights,
                           cache=cache,
                           beta_init=None, u_init=None, v_init=None, y_init=None, z_init=None,
                           **iteration_counter(solver, 0),
                           verbose=False,
                           **settings)
        else:
            state, _ = SOLVE_PATH_STEP(X, lambda1, lambda2, weights, state, cache, solver, settings)

        estimate = extract_adjacency(state["u"], p, symmetry="and", threshold=0.0)[upper] > 0
        true_positive_rate.append(np.sum(estimate & truth) / truth.sum())
        false_positive_rate.append(np.sum(estimate & ~truth) / (~truth).sum())

    return np.array(false_positive_rate), np.array(true_positive_rate)


def RUN_EDGE_RECOVERY(sample_sizes, p, n_datasets, seed, block_settings, grid_settings, lambda2_cluster_counts,
                      weightings, weighting_labels, stars_settings, weight_settings, scan_settings, path_settings,
                      solver, solver_settings, n_jobs):

    results = {}

    for size_index, n in enumerate(sample_sizes):

        setting_seed = seed + 1000 * size_index
        datasets     = [generate_graph(n, p, block_settings, setting_seed + replicate) for replicate in range(n_datasets)]

        fits = Parallel(n_jobs=n_jobs)(
            delayed(FIT_MGLASSO_PATHS)(X, weightings, stars_settings, weight_settings, scan_settings,
                                       path_settings, solver, solver_settings, setting_seed + replicate)
            for replicate, (X, adjacency) in enumerate(datasets)
        )

        lambda2_values = {
            weighting: [float(np.median([lambda2_at_cluster_count(fit[weighting]["levels"], count) for fit in fits]))
                        for count in lambda2_cluster_counts]
            for weighting in weightings
        }

        jobs = [(weighting, index, replicate) for weighting in weightings
                for index in range(len(lambda2_cluster_counts)) for replicate in range(n_datasets)]
        curves = Parallel(n_jobs=n_jobs)(
            delayed(EDGE_RECOVERY_CURVE)(datasets[replicate][0], datasets[replicate][1],
                                         fits[replicate][weighting]["fusion_weights"],
                                         lambda1_grid(datasets[replicate][0], **grid_settings),
                                         lambda2_values[weighting][index], solver, solver_settings)
            for weighting, index, replicate in jobs
        )

        results[n] = {
            "n"              : n,
            "cluster_counts" : list(lambda2_cluster_counts),
            "lambda2_values" : lambda2_values,
            "curves"         : {weighting: [[curve for (w, i, r), curve in zip(jobs, curves) if w == weighting and i == index]
                                            for index in range(len(lambda2_cluster_counts))]
                                for weighting in weightings},
        }

        print(f"\n{'='*62}")
        print(f"  n = {n}  |  p = {p}")
        print(f"{'='*62}")
        print(f"  datasets        : {n_datasets}")
        for weighting in weightings:
            print(f"  {weighting_labels[weighting]:<18}lambda2 values : " +
                  ", ".join(f"{value:.4f}" for value in lambda2_values[weighting]))

    return results
