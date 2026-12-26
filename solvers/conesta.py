import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
import parsimony.functions as functions
import parsimony.algorithms.proximal as proximal
import parsimony.utils.maths as maths
import parsimony.utils.consts as consts
from parsimony.algorithms.utils import Info


class BlockRidge:

    def __init__(self, cache):
        self.p             = cache["p"]
        self.M             = cache["M_stack"]
        self.G             = cache["G"].T
        self.column_norm   = cache["column_norm"]
        eigenvalues        = np.linalg.eigvalsh(self.M)
        self._lambda_max   = float(eigenvalues.max())
        self._lambda_min   = float(eigenvalues.min())
        self.k             = np.float64(0.0)
        self.penalty_start = 0
        self.mean          = False

    def residual_terms(self, beta):
        blocks   = beta.reshape(self.p, self.p - 1)
        M_blocks = np.einsum("ijk,ik->ij", self.M, blocks)
        return blocks, M_blocks

    def reset(self):
        pass

    def f(self, beta):
        blocks, M_blocks = self.residual_terms(beta)
        return 0.5 * (self.column_norm.sum() - 2.0 * np.sum(self.G * blocks) + np.sum(blocks * M_blocks))

    def grad(self, beta):
        blocks, M_blocks = self.residual_terms(beta)
        return (M_blocks - self.G).reshape(-1, 1)

    def L(self):
        return self._lambda_max

    def lambda_max(self):
        return self._lambda_max

    def lambda_min(self):
        return self._lambda_min


class BlockLinearRegressionL1TV(functions.LinearRegressionL1L2TV):

    def __init__(self, cache, lambda1, lambda2, operator):
        p = cache["p"]
        super().__init__(np.zeros((1, p * (p - 1))), np.zeros((1, 1)), lambda1, np.float64(0.0), lambda2,
                         A=operator, penalty_start=0, mean=False)
        self.rr = BlockRidge(cache)
        largest_singular_value = svds(sparse.vstack(operator).tocsr(), k=1, return_singular_vectors=False)[0]
        self.tv._lambda_max    = float(largest_singular_value ** 2)

    def gap(self, beta, beta_hat=None, eps=consts.TOLERANCE, max_iter=consts.MAX_ITER):
        alpha            = self.tv.alpha(beta)
        l2_penalty       = 2.0 * eps / len(beta)
        smooth_value     = self.fmu(beta) + l2_penalty * np.sum(beta ** 2)
        blocks, M_blocks = self.rr.residual_terms(beta)
        G_beta           = np.sum(self.rr.G * blocks)
        squared_residual = self.rr.column_norm.sum() - 2.0 * G_beta + np.sum(blocks * M_blocks)
        loss_conjugate   = 0.5 * squared_residual + G_beta - self.rr.column_norm.sum()
        lAta             = self.tv.l * self.tv.Aa(alpha)
        alpha_sqsum      = sum(np.sum(a ** 2) for a in alpha)
        z                = -(M_blocks - self.rr.G).reshape(-1, 1)
        penalty_conjugate = (1.0 / (2.0 * l2_penalty)) * np.sum(maths.positive(np.abs(z - lAta) - self.l1.l) ** 2) \
                          + 0.5 * self.tv.l * self.tv.get_mu() * alpha_sqsum
        return smooth_value + loss_conjugate + penalty_conjugate


def CONESTA_OPERATOR(cache, fusion_weights):

    p         = cache["p"]
    pm1       = p - 1
    keep      = np.flatnonzero(fusion_weights > 0.0)
    pair_head = cache["pair_head"][keep]
    pair_tail = cache["pair_tail"][keep]
    tau_map   = cache["tau_map"][keep]
    weights   = fusion_weights[keep]
    rows      = np.arange(len(keep))
    operator  = []
    for r in range(pm1):
        columns = np.concatenate([pair_head * pm1 + r, pair_tail * pm1 + tau_map[:, r]])
        values  = np.concatenate([weights, -weights])
        operator.append(sparse.csr_matrix((values, (np.concatenate([rows, rows]), columns)), shape=(len(keep), p * pm1)))
    return operator


def CONESTA_SOLVER(X, lambda1, lambda2, fusion_weights, eps, max_iter, cache, beta_init):

    p         = cache["p"]
    operator  = CONESTA_OPERATOR(cache, fusion_weights)
    function  = BlockLinearRegressionL1TV(cache, lambda1, lambda2, operator)
    algorithm = proximal.CONESTA(eps=eps, max_iter=max_iter, info=[Info.num_iter, Info.fvalue, Info.converged])

    start      = beta_init.T.reshape(-1, 1).copy()
    beta_vec   = algorithm.run(function, start)
    beta       = beta_vec[:, 0].reshape(p, p - 1).T
    objectives = [function.f(start)] + list(np.asarray(algorithm.info_get(Info.fvalue)).ravel())

    return {
        "beta"        : beta,
        "objectives"  : objectives,
        "n_iters"     : int(algorithm.info_get(Info.num_iter)),
        "stop_reason" : "converged" if algorithm.info_get(Info.converged) else "max_iter",
    }
