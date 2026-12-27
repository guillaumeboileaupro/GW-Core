# SPDX-License-Identifier: GPL-3.0-only
"""Small, detector-neutral reference operations for complex spectral matrices."""

from math import fsum, isfinite
from typing import TypeAlias

Matrix: TypeAlias = tuple[tuple[complex, ...], ...]


def _matrix(values: Matrix, label: str) -> Matrix:
    rows = tuple(tuple(complex(value) for value in row) for row in values)
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"{label} must be a nonempty rectangular matrix")
    if any(not (isfinite(z.real) and isfinite(z.imag)) for row in rows for z in row):
        raise ValueError(f"{label} must contain finite values")
    return rows


def _sum_complex(values: tuple[complex, ...]) -> complex:
    if any(not (isfinite(z.real) and isfinite(z.imag)) for z in values):
        raise ValueError("matrix product overflow")
    try:
        return complex(fsum(z.real for z in values), fsum(z.imag for z in values))
    except OverflowError as exc:
        raise ValueError("matrix product overflow") from exc


def project_covariance(covariance: Matrix, transform: Matrix) -> Matrix:
    """Return W C W* for one frequency bin, where W* is the conjugate transpose.

    Rows of W denote output channels, columns denote input channels.
    This is a linear algebra reference, not a physical detector response.
    It does not certify Hermiticity, positive semidefiniteness or units.
    The input matrices must use compatible channel bases and conventions.
    """
    c = _matrix(covariance, "covariance")
    w = _matrix(transform, "transform")
    n = len(c)
    if len(c[0]) != n:
        raise ValueError("covariance must be square")
    if len(w[0]) != n:
        raise ValueError("transform input dimension must match covariance")

    intermediate = tuple(
        tuple(_sum_complex(tuple(row[k] * c[k][j] for k in range(n))) for j in range(n))
        for row in w
    )
    return tuple(
        tuple(
            _sum_complex(tuple(row[k] * other[k].conjugate() for k in range(n)))
            for other in w
        )
        for row in intermediate
    )
