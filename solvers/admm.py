import numpy as np

from solvers.solver_helpers import soft_threshold, block_soft_threshold_columns, pair_differences, apply_D_T


def ADMM_SOLVER(X, lambda1, lambda2, fusion_weights,
                rho, theta,
                mu_rho, gamma_rho,
                eps_abs, eps_rel,
                max_iter,
                cache,
                beta_init, u_init, v_init, y_init, z_init,
                verbose):

    p           = cache["p"]
    pm1         = p - 1
    q           = cache["q"]
    pair_head   = cache["pair_head"]
    pair_tail   = cache["pair_tail"]
    tau_map     = cache["tau_map"]
    M_stack     = cache["M_stack"]
    G           = cache["G"]
    column_norm = cache["column_norm"]
    linearization = cache["linearization"]
    identity    = np.eye(pm1)

    def D(beta_val):
        return pair_differences(beta_val, pair_head, pair_tail, tau_map)

    def D_T(w):
        return apply_D_T(np.ascontiguousarray(w), pair_head, pair_tail, tau_map, p)

    def M_times(beta_val):
        return np.matmul(M_stack, beta_val.T[:, :, None])[:, :, 0].T

    def objective(beta_val, M_beta, diff_val):
        fidelity = 0.5 * (np.sum(column_norm) - 2.0 * np.sum(G * beta_val) + np.sum(beta_val * M_beta))
        sparsity = lambda1 * np.sum(np.abs(beta_val))
        fusion   = lambda2 * np.sum(fusion_weights * np.linalg.norm(diff_val, axis=0))
        return fidelity + sparsity + fusion

    def build_inverse(rho_val):
        return np.linalg.inv(M_stack + rho_val * (linearization + 1.0) * identity)

    H_inv = build_inverse(rho)

    def H_solve(rhs):
        return np.matmul(H_inv, rhs.T[:, :, None])[:, :, 0].T

    if beta_init is not None:
        beta = beta_init.copy()
    else:
        beta = H_solve(G)

    diff_beta = D(beta)
    M_beta    = M_times(beta)

    u = u_init.copy() if u_init is not None else beta.copy()
    v = v_init.copy() if v_init is not None else diff_beta.copy()
    y = y_init.copy() if y_init is not None else np.zeros((pm1, p))
    z = z_init.copy() if z_init is not None else np.zeros((pm1, q))

    primal_residuals = []
    dual_residuals   = []
    objectives       = [objective(beta, M_beta, diff_beta)]
    stop_reason      = "max_iter"

    if verbose:
        print(f"  {'iter':>6}  {'r_primal':>12}  {'s_dual':>12}  {'obj':>16}  {'rho':>10}")
        print(f"  {'-'*64}")

    for iteration in range(1, max_iter + 1):

        r_all = G + rho * u + y + linearization * rho * beta \
              + D_T(rho * (v - diff_beta) + z)

        beta_new = H_solve(r_all)

        M_beta_new = M_times(beta_new)
        diff_new   = D(beta_new)
        obj        = objective(beta_new, M_beta_new, diff_new)

        beta_rlx = theta * beta_new + (1.0 - theta) * u
        diff_rlx = theta * diff_new + (1.0 - theta) * v

        u_new = soft_threshold(beta_rlx - y / rho, lambda1 / rho)

        v_new = block_soft_threshold_columns(diff_rlx - z / rho, lambda2 * fusion_weights / rho)

        y = y + rho * (u_new - beta_rlx)

        z = z + rho * (v_new - diff_rlx)

        beta      = beta_new
        diff_beta = diff_new
        M_beta    = M_beta_new
        u         = u_new
        v         = v_new

        dual_sum = y + D_T(z)
        grad_f   = M_beta - G

        r_primal = np.sqrt(np.linalg.norm(u - beta) ** 2 + np.linalg.norm(v - diff_beta) ** 2)
        s_dual   = np.linalg.norm(grad_f - dual_sum)

        eps_primal = eps_abs * np.sqrt(p * pm1 + q * pm1) \
                   + eps_rel * max(np.sqrt(np.linalg.norm(beta) ** 2 + np.linalg.norm(diff_beta) ** 2),
                                   np.sqrt(np.linalg.norm(u) ** 2 + np.linalg.norm(v) ** 2))
        eps_dual   = eps_abs * np.sqrt(p * pm1) \
                   + eps_rel * max(np.linalg.norm(grad_f), np.linalg.norm(dual_sum))

        primal_residuals.append(r_primal)
        dual_residuals.append(s_dual)
        objectives.append(obj)

        converged = (r_primal <= eps_primal) and (s_dual <= eps_dual)

        if verbose:
            if iteration % 100 == 0 or converged:
                print(f"  {iteration:>6}  {r_primal:>12.3e}  {s_dual:>12.3e}  {obj:>16.6f}  {rho:>10.4f}")

        if converged:
            stop_reason = "converged"
            if verbose:
                print(f"  converged at iter={iteration}")
            break

        primal_ratio = r_primal / eps_primal
        dual_ratio   = s_dual   / eps_dual
        if primal_ratio > mu_rho * dual_ratio:
            rho   = rho * gamma_rho
            H_inv = build_inverse(rho)
        elif dual_ratio > mu_rho * primal_ratio:
            rho   = rho / gamma_rho
            H_inv = build_inverse(rho)

    return {
        "beta"             : beta,
        "u"                : u,
        "v"                : v,
        "y"                : y,
        "z"                : z,
        "rho"              : rho,
        "n_iters"          : iteration,
        "primal_residuals" : primal_residuals,
        "dual_residuals"   : dual_residuals,
        "objectives"       : objectives,
        "stop_reason"      : stop_reason,
    }
