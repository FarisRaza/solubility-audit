"""Absolute-residual split conformal intervals with finite-sample correction."""
from __future__ import annotations
import math
import numpy as np


def conformal_radius(residuals, alpha: float = 0.1) -> float:
    """Return the ceil((n+1)(1-alpha))-th ordered absolute residual.

    If the requested rank exceeds n, use +infinity. A finite-sample coverage
    guarantee requires exchangeable calibration/test examples and a model that
    did not use calibration labels. Scaffold-shifted partitions lack that guarantee.
    """
    if not 0 < alpha < 1:
        raise ValueError('alpha must lie strictly between zero and one')
    values = np.abs(np.asarray(residuals, dtype=float))
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError('Residuals must be a nonempty finite one-dimensional array')
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return float('inf') if rank > len(values) else float(np.sort(values)[rank - 1])
