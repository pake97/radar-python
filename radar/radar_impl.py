from __future__ import annotations

from dataclasses import dataclass
from operator import attrgetter
import heapq
import numpy as np

from scipy.sparse import csr_matrix, diags, identity
from scipy.sparse.linalg import splu


@dataclass(slots=True)
class Node:
    key: int
    val: float

    def __repr__(self) -> str:
        return f"Node {self.key}: {self.val}"


class RadarImpl:
    """
    Python port of the provided ojAlgo-based RADAR implementation.

    Notes:
      - X is treated as dense (n x m).
      - A is treated as sparse (n x n), strongly recommended for large graphs.
      - This 'exact' port still forms W as an (n x n) dense matrix => not feasible for huge n.
    """

    @staticmethod
    def score_from_radar(
        X: np.ndarray,
        A: csr_matrix,
        alpha: float,
        beta: float,
        gamma: float,
        niters: int,
        top_m: int,
        *,
        early_stop_tol: float = 1e-3,
        max_n_for_exact_W: int = 20000,  # safety guard; tune based on RAM
        eps: float = 1e-12,
    ) -> list[Node]:
        """
        Wrapper that returns top_m nodes with highest anomaly scores.

        Score_i = sum_j R[i, j]^2  (row-wise squared norm)
        """
        R = RadarImpl.radar(
            X, A, alpha, beta, gamma, niters,
            early_stop_tol=early_stop_tol,
            max_n_for_exact_W=max_n_for_exact_W,
            eps=eps,
        )

        # Row-wise squared norms (n,)
        scores = np.einsum("ij,ij->i", R, R)

        m = min(int(top_m), scores.shape[0])
        # Top-k without sorting whole array
        idx = np.argpartition(scores, -m)[-m:]
        idx = idx[np.argsort(scores[idx])[::-1]]

        return [Node(int(i), float(scores[i])) for i in idx]

    @staticmethod
    def radar(
        X: np.ndarray,
        A: csr_matrix,
        alpha: float,
        beta: float,
        gamma: float,
        niters: int,
        *,
        early_stop_tol: float = 1e-3,
        max_n_for_exact_W: int = 20000,
        eps: float = 1e-12,
    ) -> np.ndarray:
        """
        Faithful translation of Java radar(...), optimized:
          - A and Laplacian are sparse CSR
          - Diagonals stored as 1D arrays
          - Uses sparse LU solve instead of matrix inverse
          - BUT still forms W (n x n) in dense form (inherent to this code)
        """
        X = np.asarray(X, dtype=np.float64, order="C")
        if not isinstance(A, csr_matrix):
            A = csr_matrix(A, dtype=np.float64)

        n, m = X.shape

        # Guardrail: exact W is n x n dense => huge memory
        # float64 matrix takes ~8*n*n bytes.
        if n > max_n_for_exact_W:
            raise ValueError(
                f"Exact RADAR port would allocate dense n×n matrices (W, XXt, XRT). "
                f"n={n} exceeds max_n_for_exact_W={max_n_for_exact_W}. "
                f"This implementation is not scalable without changing the algorithm."
            )

        ones_n = np.ones((n,), dtype=np.float64)
        ones_m = np.ones((m,), dtype=np.float64)

        # Degree vector: deg = A * 1
        deg = A @ ones_n  # (n,)
        # Laplacian L = D - A (sparse)
        D = diags(deg, offsets=0, format="csr")
        L = D - A  # csr

        # Dr, Dw are diagonal matrices; store as vectors (diagonals)
        dr = np.ones((n,), dtype=np.float64)
        dw = np.ones((n,), dtype=np.float64)

        # Initial R = (I + beta*Dr + gamma*L)^-1 X
        R = RadarImpl._solve_M_times(
            X, L, dr, beta, gamma
        )  # (n x m)

        obj = np.empty((niters,), dtype=np.float64)

        # Precompute XXt (dense) because this exact port uses it repeatedly
        XXt = X @ X.T  # (n x n) dense

        for it in range(niters):
            # ---- update W ----
            # S = XXt + alpha*Dw
            # W = S^-1 * (XXt - X R^T)
            S = XXt + (alpha * np.diag(dw))  # dense
            T = XXt - (X @ R.T)              # dense

            # Solve S W = T  (avoid inverse)
            # For SPD you could use cho_factor; keeping generic solve here.
            W = np.linalg.solve(S, T)  # dense n x n

            # Wtmp = sqrt( (W ⊙ W) * 1 )
            # row-wise L2 norms of W rows: sqrt(sum_j W_ij^2)
            w_row_norm = np.sqrt(np.einsum("ij,ij->i", W, W) + eps)  # (n,)
            dw = 0.5 / w_row_norm  # diagonal update (vector)

            # ---- update R ----
            # R = (I + beta*Dr + gamma*L)^-1 * (X - W^T X)
            WX = W.T @ X  # (n x m) dense
            RHS = X - WX

            R = RadarImpl._solve_M_times(RHS, L, dr, beta, gamma)  # (n x m)

            # Rtmp = sqrt( (R ⊙ R) * 1_m ) => row-wise L2 norms of R rows
            r_row_norm = np.sqrt(np.einsum("ij,ij->i", R, R) + eps)  # (n,)
            dr = 0.5 / r_row_norm

            # ---- objective (close port, but computed efficiently) ----
            # ||X - W^T X - R||_F^2
            resid = X - WX - R
            fro2 = float(np.einsum("ij,ij->", resid, resid))

            # alpha * sum(Wtmp) + beta * sum(Rtmp)
            reg = float(alpha * np.sum(w_row_norm) + beta * np.sum(r_row_norm))

            # gamma * trace(R^T L R)
            # compute as sum over columns: r_k^T L r_k
            # L is sparse
            LR = L @ R  # (n x m)
            smooth = float(gamma * np.einsum("ij,ij->", R, LR))

            obj[it] = fro2 + reg + smooth

            if it >= 2 and abs(obj[it] - obj[it - 1]) < early_stop_tol:
                # early stop like Java
                break

        return R

    @staticmethod
    def _solve_M_times(
        B: np.ndarray,
        L: csr_matrix,
        dr: np.ndarray,
        beta: float,
        gamma: float,
    ) -> np.ndarray:
        """
        Solve (I + beta*diag(dr) + gamma*L) * X = B for X.
        Uses sparse LU each call (matrix changes because dr changes).
        """
        n = B.shape[0]
        # M = I + beta*Dr + gamma*L
        M = (identity(n, format="csr") +
             diags(beta * dr, 0, format="csr") +
             (gamma * L))

        # Sparse LU factorization (good general-purpose choice).
        # Note: Factorization each iteration can be expensive, but avoids explicit inverse.
        lu = splu(M.tocsc())
        # Solve for each column of B
        Xsol = np.empty_like(B, dtype=np.float64, order="C")
        for j in range(B.shape[1]):
            Xsol[:, j] = lu.solve(B[:, j])
        return Xsol
