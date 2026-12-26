import inspect
import numpy as np

from solvers.solver_helpers import build_solver_cache, restrict_solver_cache


def iteration_counter(solver, k_start):
    return {"k_start": k_start} if "k_start" in inspect.signature(solver).parameters else {}


def SOLVE_PATH_STEP(X, lambda1, lambda2, fusion_weights, state, cache, solver, solver_settings):

    warm_settings = {key: value for key, value in solver_settings.items() if key != "rho"}

    result = solver(X, lambda1, lambda2, fusion_weights,
                    rho=state["rho"],
                    cache=cache,
                    beta_init=state["beta"], u_init=state["u"], v_init=state["v"],
                    y_init=state["y"], z_init=state["z"],
                    **iteration_counter(solver, state.get("k_end", 0)),
                    verbose=False,
                    **warm_settings)
    if result["stop_reason"] == "converged":
        return result, "warm"

    result = solver(X, lambda1, lambda2, fusion_weights,
                    rho=state["rho"],
                    cache=cache,
                    beta_init=state["beta"], u_init=state["u"], v_init=state["v"],
                    y_init=np.zeros_like(state["y"]), z_init=np.zeros_like(state["z"]),
                    **iteration_counter(solver, state.get("k_end", 0)),
                    verbose=False,
                    **warm_settings)
    if result["stop_reason"] == "converged":
        return result, "dual_reset"

    result = solver(X, lambda1, lambda2, fusion_weights,
                    cache=cache,
                    beta_init=None, u_init=None, v_init=None, y_init=None, z_init=None,
                    **iteration_counter(solver, 0),
                    verbose=False,
                    **solver_settings)
    return result, "cold"


def FUSED_PAIRS(state):
    return np.linalg.norm(state["v"], axis=0) == 0.0


def MERGE_CLUSTERS(clusters, fused, pair_head, pair_tail):
    merged = clusters.copy()
    for k_idx in np.flatnonzero(fused):
        li, lj = merged[pair_head[k_idx]], merged[pair_tail[k_idx]]
        if li != lj:
            merged[merged == lj] = li
    _, merged = np.unique(merged, return_inverse=True)
    return merged


def MGLASSO_PATH(X, lambda1, fusion_weights, lambda2_start, lambda2_factor, max_merge, min_factor, solver,
                 solver_settings):

    n, p            = X.shape
    all_weights     = fusion_weights
    cache, fusion_weights = restrict_solver_cache(build_solver_cache(X), fusion_weights)
    pair_head       = cache["pair_head"]
    pair_tail       = cache["pair_tail"]

    state           = solver(X, lambda1, 0.0, fusion_weights,
                             cache=cache,
                             beta_init=None, u_init=None, v_init=None, y_init=None, z_init=None,
                             **iteration_counter(solver, 0),
                             verbose=False,
                             **solver_settings)

    clusters        = np.arange(p)
    fused           = np.zeros(cache["q"], dtype=bool)
    n_clusters_prev = p
    penalized       = fusion_weights > 0.0

    path_results    = [{
        "iteration"   : 0,
        "beta"        : state["beta"],
        "u"           : state["u"],
        "clusters"    : clusters.copy(),
        "fused_pairs" : fused.copy(),
        "lambda2"     : 0.0,
        "n_iters"     : state["n_iters"],
        "n_clusters"  : n_clusters_prev,
        "solve_mode"  : "cold",
        "stop_reason" : state["stop_reason"],
    }]

    lambda2_prev    = 0.0
    lambda2         = lambda2_start
    factor          = lambda2_factor
    iteration       = 0
    n_solves        = 0

    print(f"\n  lambda1 = {lambda1:.6f}")
    print(f"  penalized pairs = {cache['q']}, linearization constant = {cache['linearization']:.1f}")
    print(f"  {'iter':>5}  {'lambda2':>12}  {'n_clusters':>12}  {'admm_iters':>12}  {'solve':>10}")
    print(f"  {'-'*62}")

    while not fused[penalized].all():

        n_solves              += 1
        trial_state, mode      = SOLVE_PATH_STEP(X, lambda1, lambda2, fusion_weights, state, cache, solver, solver_settings)
        trial_fused            = FUSED_PAIRS(trial_state) & penalized
        trial_clusters         = MERGE_CLUSTERS(clusters, trial_fused, pair_head, pair_tail)
        n_clusters_curr        = len(np.unique(trial_clusters))

        if n_clusters_prev - n_clusters_curr > max_merge and factor > min_factor and lambda2_prev > 0.0:
            factor  = np.sqrt(factor)
            lambda2 = lambda2_prev * factor
            continue

        iteration    += 1
        state         = trial_state
        fused         = trial_fused
        clusters      = trial_clusters

        if n_clusters_curr != n_clusters_prev or fused[penalized].all():
            level = {
                "iteration"   : iteration,
                "beta"        : state["beta"],
                "u"           : state["u"],
                "clusters"    : clusters.copy(),
                "fused_pairs" : fused.copy(),
                "lambda2"     : lambda2,
                "n_iters"     : state["n_iters"],
                "n_clusters"  : n_clusters_curr,
                "solve_mode"  : mode,
                "stop_reason" : state["stop_reason"],
            }
            if n_clusters_curr == n_clusters_prev:
                path_results[-1] = level
            else:
                path_results.append(level)
            print(f"  {iteration:>5}  {lambda2:>12.8f}  {n_clusters_curr:>12}  {state['n_iters']:>12}  {mode:>10}")
            n_clusters_prev = n_clusters_curr

        lambda2_prev = lambda2
        factor       = min(lambda2_factor, factor ** 2)
        lambda2      = lambda2 * factor

    complete_weights = np.where(all_weights > 0.0, all_weights, all_weights[all_weights > 0.0].min())
    complete_state   = solver(X, lambda1, path_results[-1]["lambda2"], complete_weights,
                              cache=build_solver_cache(X),
                              beta_init=state["beta"], u_init=None, v_init=None, y_init=None, z_init=None,
                              **iteration_counter(solver, 0),
                              verbose=False,
                              **solver_settings)
    path_results[-1]["beta"]        = complete_state["beta"]
    path_results[-1]["u"]           = complete_state["u"]
    path_results[-1]["n_iters"]     = complete_state["n_iters"]
    path_results[-1]["stop_reason"] = complete_state["stop_reason"]
    path_results[-1]["solve_mode"]  = "complete"

    print(f"  {'-'*62}")
    print(f"  complete fusion solve : {complete_state['n_iters']} iterations ({complete_state['stop_reason']})")
    print(f"  total path iterations : {iteration}")
    print(f"  total solves          : {n_solves}")
    print(f"  total levels stored   : {len(path_results)}")

    return {
        "path_results" : path_results,
        "n_iterations" : iteration,
        "n_solves"     : n_solves,
        "lambda1"      : lambda1,
    }
