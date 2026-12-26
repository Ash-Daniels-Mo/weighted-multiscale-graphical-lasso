import numpy as np
import rpy2.robjects as ro
from rpy2.robjects.packages import importr
from rpy2.robjects import numpy2ri

from solvers.solver_helpers import build_solver_cache, restrict_solver_cache
from path_algorithm.mglasso_path import iteration_counter, SOLVE_PATH_STEP, FUSED_PAIRS


numpy2ri.activate()
huge = importr("huge")


def estimate_lambda_stars(df, method, nlambda, rep_num, stars_thresh):
    X    = df.values
    n, p = X.shape
    r_X  = ro.r.matrix(ro.FloatVector(X.flatten(order='F')), nrow=n, ncol=p)

    out   = huge.huge(r_X, method=method, nlambda=nlambda)
    out_s = huge.huge_select(out, criterion="stars",
                             **{"stars.thresh": stars_thresh,
                                "rep.num"     : rep_num})

    opt_lambda = float(np.array(out_s.rx2("opt.lambda"))[0])

    return {
        "opt_lambda" : opt_lambda,
        "huge_out"   : out,
        "stars_out"  : out_s,
        "n"          : n,
        "p"          : p,
    }


def scaled_stars_lambda(df, name, stars_settings):
    stars         = estimate_lambda_stars(df, **stars_settings)
    opt_lambda    = stars["opt_lambda"]
    n             = stars["n"]
    p             = stars["p"]
    lambda_scaled = opt_lambda * n

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  n                    : {n}")
    print(f"  p                    : {p}")
    print(f"  StARS lambda (raw)   : {opt_lambda:.6f}")
    print(f"  lambda1 (raw x n)    : {lambda_scaled:.6f}")

    return lambda_scaled


def FIND_LAMBDA2_START(X, lambda1, fusion_weights, lambda2_scan_start, lambda2_scan_factor, solver, solver_settings):

    cache, fusion_weights = restrict_solver_cache(build_solver_cache(X), fusion_weights)
    pair_head = cache["pair_head"]
    pair_tail = cache["pair_tail"]

    state     = solver(X, lambda1, 0.0, fusion_weights,
                       cache=cache,
                       beta_init=None, u_init=None, v_init=None, y_init=None, z_init=None,
                       **iteration_counter(solver, 0),
                       verbose=False,
                       **solver_settings)

    zero_nodes = np.all(state["u"] == 0.0, axis=0)
    penalized  = fusion_weights > 0.0
    lambda2    = lambda2_scan_start

    while True:
        state, _ = SOLVE_PATH_STEP(X, lambda1, lambda2, fusion_weights, state, cache, solver, solver_settings)
        fused    = FUSED_PAIRS(state) & penalized
        genuine  = fused & penalized & ~(zero_nodes[pair_head] & zero_nodes[pair_tail])
        if genuine.any() or fused[penalized].all():
            break
        lambda2  = lambda2 * lambda2_scan_factor

    lambda2_start = lambda2 / lambda2_scan_factor

    print(f"\n  lambda1                  = {lambda1:.6f}")
    print(f"  first fusion at lambda2  = {lambda2:.6f}")
    print(f"  lambda2_start            = {lambda2_start:.6f}")

    return lambda2_start
