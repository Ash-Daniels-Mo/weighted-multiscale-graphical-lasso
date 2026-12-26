import io
import contextlib
import numpy as np
import pandas as pd
import rpy2.robjects as ro

from path_algorithm.mglasso_path import MGLASSO_PATH
from path_algorithm.penalty_selection import scaled_stars_lambda, FIND_LAMBDA2_START
from fusion_weights.fusion_weights import BUILD_FUSION_WEIGHTS


def FIT_MGLASSO_PATH(X, stars_settings, weight_settings, scan_settings, path_settings, solver, solver_settings,
                     stars_seed):

    n, p     = X.shape
    settings = {**solver_settings, "rho": n / p}

    with contextlib.redirect_stdout(io.StringIO()):
        ro.r(f"set.seed({stars_seed})")
        lambda1        = scaled_stars_lambda(pd.DataFrame(X), "simulation", stars_settings)
        fusion_weights = BUILD_FUSION_WEIGHTS(X, **weight_settings)
        lambda2_start  = FIND_LAMBDA2_START(X, lambda1, fusion_weights, **scan_settings, solver=solver,
                                            solver_settings=settings)
        path           = MGLASSO_PATH(X, lambda1, fusion_weights, lambda2_start, **path_settings, solver=solver,
                                      solver_settings=settings)

    return {
        "lambda1"        : lambda1,
        "fusion_weights" : fusion_weights,
        "lambda2_start"  : lambda2_start,
        "levels"         : path["path_results"],
    }


def FIT_MGLASSO_PATHS(X, weightings, stars_settings, weight_settings, scan_settings, path_settings, solver,
                      solver_settings, stars_seed):

    n, p     = X.shape
    settings = {**solver_settings, "rho": n / p}
    fits     = {}

    with contextlib.redirect_stdout(io.StringIO()):
        ro.r(f"set.seed({stars_seed})")
        lambda1  = scaled_stars_lambda(pd.DataFrame(X), "simulation", stars_settings)
        weighted = BUILD_FUSION_WEIGHTS(X, **weight_settings)
        for weighting in weightings:
            fusion_weights  = weighted if weighting == "weighted" else np.ones_like(weighted)
            lambda2_start   = FIND_LAMBDA2_START(X, lambda1, fusion_weights, **scan_settings, solver=solver,
                                                 solver_settings=settings)
            path            = MGLASSO_PATH(X, lambda1, fusion_weights, lambda2_start, **path_settings, solver=solver,
                                           solver_settings=settings)
            fits[weighting] = {
                "lambda1"        : lambda1,
                "fusion_weights" : fusion_weights,
                "lambda2_start"  : lambda2_start,
                "levels"         : path["path_results"],
            }

    return fits
