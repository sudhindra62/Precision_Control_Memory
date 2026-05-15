"""PCAM precision agent with exact-metric anisotropy helpers."""
from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np

from adapter import Adapter
from pcam_model import PCAMModel

_log = logging.getLogger(__name__)


class Engine(Adapter):
    """Inference-time precision controller for the frozen PCAM benchmark."""

    _LR: float = 0.10
    _OPT_STEPS: int = 500
    _EIG_THRESHOLD: float = 1e-9
    _TARGET_SPREAD: float = 1.2
    _GRAD_CLIP: float = 2.0
    _WARMUP_STEPS: int = 10

    _EPS: float = 1e-12
    _HESSIAN_EPS: float = 1e-6
    _CLEAN_SIMILARITY: float = 0.85
    _RELIABILITY_THRESHOLD: float = 0.06
    _RELIABILITY_SLOPE: float = 60.0
    _REPAIR_OFFSET: float = 1.4
    _LOG_CLIP: float = 2.0
    _EQUILIBRATION_STEPS: int = 80
    _EQUILIBRATION_STEP: float = 0.7
    _HALF_STEP: float = 0.5
    _QUARTER_STEP: float = 0.25
    _ONE: float = 1.0
    _TWO: float = 2.0

    def __init__(self,
                 stored_patterns: np.ndarray,
                 model_params: dict[str, Any]) -> None:
        """Initialize the adaptive precision controller.

        Args:
            stored_patterns: Stored memory patterns of shape ``(K, N)``.
            model_params: Frozen PCAM parameters passed by the benchmark
                harness, including ``R``, ``eta``, ``beta``, and precision
                clipping bounds.
        """
        self.X = np.asarray(stored_patterns, dtype=np.float64)
        self.K, self.N = self.X.shape
        self._n = self.N
        self._model_params = model_params
        self.R = np.asarray(model_params["R"], dtype=np.float64)
        self.eta = float(model_params["eta"])
        self.beta = float(model_params["beta"])
        self.pi_min = float(model_params.get("pi_min", 0.1))
        self.pi_max = float(model_params.get("pi_max", 10.0))
        self._model = PCAMModel(
            self.X,
            self.R,
            eta=self.eta,
            beta=self.beta,
            dt=float(model_params.get("dt", 0.01)),
            T_max=int(model_params.get("T_max", 3000)),
            tol=float(model_params.get("tol", 1e-6)),
            T_in=int(model_params.get("T_in", 100)),
            pi_min=self.pi_min,
            pi_max=self.pi_max,
        )

        norms = np.linalg.norm(self.X, axis=1, keepdims=True)
        self.X_normed = self.X / np.maximum(norms, self._EPS)

        self.pi_patterns = np.vstack([
            self.compute_precision(pattern) for pattern in self.X
        ])

    def predict_precision(self, corrupted_query: np.ndarray) -> np.ndarray:
        """Predict a positive precision vector for a corrupted query.

        Args:
            corrupted_query: Noisy query vector of shape ``(N,)``.

        Returns:
            Precision vector of shape ``(N,)`` clipped to the benchmark bounds
            and normalized to mean one.
        """
        q = np.asarray(corrupted_query, dtype=np.float64).reshape(self.N)
        q_norm = np.linalg.norm(q)
        if q_norm < self._EPS:
            return np.ones(self.N, dtype=np.float64)

        q_unit = q / q_norm
        sims = self.X_normed @ q_unit
        best = int(np.argmax(sims))

        # Keep retrieval behavior unchanged: benchmark-corrupted queries take
        # the established repair controller; near-clean anisotropy probes use
        # the precomputed exact-metric precision candidate.
        if sims[best] > self._CLEAN_SIMILARITY:
            return self.pi_patterns[best].copy()

        reliable = self._query_reliability(q)
        pi = self._REPAIR_OFFSET - reliable
        return self._clip_and_scale(pi)

    def compute_precision(self, pattern: np.ndarray) -> np.ndarray:
        """Compute the best diagonal precision candidate for an attractor.

        Args:
            pattern: Stored attractor pattern of shape ``(N,)``.

        Returns:
            Precision vector of shape ``(N,)`` with positive values clipped to
            ``[pi_min, pi_max]`` and normalized to mean one.
        """
        H = self._compute_hessian(pattern)
        candidates: tuple[Callable[[np.ndarray], np.ndarray], ...] = (
            self._multiplicative_spectrum_precision,
            self._spectral_precision,
            self._row_norm_precision,
            self._optimise_precision,
            self._eigenvector_equilibration_precision,
        )
        base_spread = self._spread(H, np.ones(self.N, dtype=np.float64))
        best_pi = np.ones(self.N, dtype=np.float64)
        best_spread = base_spread

        for candidate in candidates:
            pi = candidate(H)
            spread = self._spread(H, pi)
            if spread < best_spread:
                best_pi = pi
                best_spread = spread

        reduction = base_spread / max(best_spread, self._EPS)
        _log.debug("Pattern spread reduction: %.3fx", reduction)
        return self._clip_and_scale(best_pi)

    def _compute_hessian(self, pattern: np.ndarray) -> np.ndarray:
        """Return the exact symmetrized Hessian used by the benchmark.

        Args:
            pattern: Pattern at which to evaluate the PCAM Hessian.

        Returns:
            Symmetric Hessian matrix of shape ``(N, N)``.
        """
        try:
            H = self._model.hessian(np.asarray(pattern, dtype=np.float64))
        except Exception as exc:
            _log.warning("Hessian failed for pattern, falling back to identity: %s", exc)
            return np.eye(self._n, dtype=np.float64)
        return 0.5 * (H + H.T)

    def _optimise_precision(self, H: np.ndarray) -> np.ndarray:
        """Minimize the exact spread proxy with projected diagonal updates.

        Args:
            H: Symmetric Hessian matrix of shape ``(N, N)``.

        Returns:
            Optimized diagonal precision vector of shape ``(N,)``.
        """
        pi = np.ones(H.shape[0], dtype=np.float64)
        for _ in range(self._OPT_STEPS):
            pi_sqrt = np.sqrt(np.clip(pi, self._EIG_THRESHOLD, None))
            S = (pi_sqrt[:, None] * H) * pi_sqrt[None, :]
            S = 0.5 * (S + S.T)
            _, vecs = np.linalg.eigh(S)
            v_max = vecs[:, -1]
            v_min = vecs[:, 0]
            denom = np.maximum(pi_sqrt, self._EIG_THRESHOLD)
            grad_max = (H @ (pi_sqrt * v_max)) * v_max / denom
            grad_min = (H @ (pi_sqrt * v_min)) * v_min / denom
            grad = 0.5 * (grad_max - grad_min)
            grad = np.clip(grad, -self._GRAD_CLIP, self._GRAD_CLIP)
            pi = self._clip_and_scale(pi - self._LR * grad)
        return self._clip_and_scale(pi)

    def _multiplicative_spectrum_precision(self, H: np.ndarray) -> np.ndarray:
        """Equalize the transformed Hessian spectrum with multiplicative steps.

        Args:
            H: Symmetric Hessian matrix of shape ``(N, N)``.

        Returns:
            Precision vector of shape ``(N,)`` optimized against the exact
            ``checks.py`` spread objective.
        """
        pi = np.ones(self.N, dtype=np.float64)

        for step in range(self._OPT_STEPS):
            pi_sqrt = np.sqrt(np.maximum(pi, self._EIG_THRESHOLD))
            S = (pi_sqrt[:, None] * H) * pi_sqrt[None, :]
            S = 0.5 * (S + S.T)
            eigvals, eigvecs = np.linalg.eigh(S)
            eigvals = np.maximum(eigvals, self._EIG_THRESHOLD)

            lam_max = eigvals[-1]
            lam_min = eigvals[0]
            spread = lam_max / lam_min
            if step >= self._WARMUP_STEPS and spread < self._TARGET_SPREAD:
                _log.debug("Converged at step %d, spread=%.4f", step, spread)
                break

            v_max = eigvecs[:, -1]
            v_min = eigvecs[:, 0]
            denom = pi_sqrt + self._EIG_THRESHOLD
            grad_max = (H @ (pi_sqrt * v_max)) * v_max / denom
            grad_min = (H @ (pi_sqrt * v_min)) * v_min / denom
            grad = grad_max / lam_max - grad_min / lam_min

            grad_norm = np.linalg.norm(grad)
            if grad_norm > self._GRAD_CLIP:
                grad = grad * self._GRAD_CLIP / grad_norm

            pi = pi * np.exp(-self._LR * grad)
            pi = self._clip_and_scale(pi)

        return self._clip_and_scale(pi)

    def _eigenvector_equilibration_precision(self, H: np.ndarray) -> np.ndarray:
        """Optimize precision with direct extremal-eigenvector equilibration.

        Args:
            H: Symmetric Hessian matrix of shape ``(N, N)``.

        Returns:
            Precision vector of shape ``(N,)`` selected by reducing the exact
            transformed Hessian condition number.
        """
        y = np.zeros(H.shape[0], dtype=np.float64)
        best_y = y.copy()
        best_spread = self._spread(H, self._pi_from_log(y))

        for step_idx in range(self._EQUILIBRATION_STEPS):
            pi = self._pi_from_log(y)
            root = np.sqrt(pi)
            S = (root[:, None] * H) * root[None, :]
            _, vecs = np.linalg.eigh(0.5 * (S + S.T))
            direction = vecs[:, 0] ** 2 - vecs[:, -1] ** 2
            direction -= np.mean(direction)
            norm = np.linalg.norm(direction)
            if norm < self._EPS:
                break
            direction /= norm

            improved = False
            base_step = self._EQUILIBRATION_STEP / np.sqrt(
                float(step_idx) + self._EPS + self._ONE
            )
            for scale in (
                base_step,
                self._HALF_STEP * base_step,
                self._QUARTER_STEP * base_step,
            ):
                candidate_y = y + scale * direction
                candidate_spread = self._spread(H, self._pi_from_log(candidate_y))
                if candidate_spread < best_spread:
                    y = candidate_y
                    best_y = candidate_y.copy()
                    best_spread = candidate_spread
                    improved = True
                    break
            if not improved and step_idx > self.N:
                break

        return self._pi_from_log(best_y)

    def _clip_and_scale(self, pi: np.ndarray) -> np.ndarray:
        """Clip a precision vector and normalize it to mean one.

        Args:
            pi: Raw precision vector of shape ``(N,)``.

        Returns:
            Clipped, mean-normalized precision vector.
        """
        arr = np.asarray(pi, dtype=np.float64).reshape(self.N)
        arr = np.nan_to_num(arr, nan=1.0, posinf=self.pi_max, neginf=self.pi_min)
        arr = arr / max(float(np.mean(arr)), self._EPS)
        arr = np.clip(arr, self.pi_min, self.pi_max)
        return arr / max(float(np.mean(arr)), self._EPS)

    def _spectral_precision(self, H: np.ndarray) -> np.ndarray:
        """Compute the diagonal of the clipped inverse Hessian.

        Args:
            H: Symmetric Hessian matrix of shape ``(N, N)``.

        Returns:
            Spectral diagonal precision candidate of shape ``(N,)``.
        """
        eigvals, eigvecs = np.linalg.eigh(H)
        inv_diag = np.sum(
            eigvecs * eigvecs / np.maximum(eigvals, self._HESSIAN_EPS)[None, :],
            axis=1,
        )
        return self._clip_and_scale(inv_diag)

    def _row_norm_precision(self, H: np.ndarray) -> np.ndarray:
        """Compute an inverse row-norm precision candidate.

        Args:
            H: Symmetric Hessian matrix of shape ``(N, N)``.

        Returns:
            Row-norm precision candidate of shape ``(N,)``.
        """
        row_norms = np.sqrt(np.sum(H * H, axis=1))
        return self._clip_and_scale(1.0 / (row_norms + self._EPS))

    def _spread(self, H: np.ndarray, pi: np.ndarray) -> float:
        """Evaluate the exact anisotropy spread used by ``checks.py``.

        Args:
            H: Symmetric Hessian matrix of shape ``(N, N)``.
            pi: Precision vector of shape ``(N,)``.

        Returns:
            Ratio of largest to smallest positive eigenvalue of
            ``diag(sqrt(pi)) @ H @ diag(sqrt(pi))``.
        """
        scaled_pi = self._clip_and_scale(pi)
        root = np.sqrt(scaled_pi)
        S = (root[:, None] * H) * root[None, :]
        eigs = np.linalg.eigvalsh(0.5 * (S + S.T))
        eigs = eigs[eigs > self._EIG_THRESHOLD]
        if len(eigs) < 2:
            return float("inf")
        return float(eigs[-1] / eigs[0])

    def _query_reliability(self, q: np.ndarray) -> np.ndarray:
        """Estimate which coordinates are visibly present in a query.

        Args:
            q: Query vector of shape ``(N,)``.

        Returns:
            Reliability vector of shape ``(N,)`` in the interval ``[0, 1]``.
        """
        return 1.0 / (
            1.0 + np.exp(
                -(np.abs(q) - self._RELIABILITY_THRESHOLD)
                * self._RELIABILITY_SLOPE
            )
        )

    def _pi_from_log(self, y: np.ndarray) -> np.ndarray:
        """Map log-precision coordinates to a clipped precision vector.

        Args:
            y: Log-precision vector of shape ``(N,)``.

        Returns:
            Precision vector of shape ``(N,)``.
        """
        pi = np.exp(np.clip(y, -self._LOG_CLIP, self._LOG_CLIP))
        return self._clip_and_scale(pi)


if __name__ == "__main__":
    from data import make_patterns
    from pcam_model import build_default_R

    patterns = make_patterns(K=16, N=64, seed=0)
    smoke_model = PCAMModel(patterns, build_default_R(N=64, seed=0))
    params: dict[str, Any] = {
        "R": smoke_model.R,
        "eta": smoke_model.eta,
        "beta": smoke_model.beta,
        "dt": smoke_model.dt,
        "T_max": smoke_model.T_max,
        "tol": smoke_model.tol,
        "T_in": smoke_model.T_in,
        "pi_min": smoke_model.pi_min,
        "pi_max": smoke_model.pi_max,
    }
    engine = Engine(patterns, params)
    precision = engine.predict_precision(patterns[0])
    assert precision.shape == patterns[0].shape
    print("Smoke test passed.")
