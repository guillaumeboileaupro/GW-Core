# SPDX-License-Identifier: GPL-3.0-only
"""Optional bounded-batch Rust reduction behind the common Welch contract."""

import numpy as np

from .contracts import SampleAxis
from .spectral_matrix import WelchEstimate, _prepare_welch


def welch_matrix_native(samples: np.ndarray, sample_axis: SampleAxis,
                        channels: tuple[str, ...], amplitude_unit: str, *,
                        segment_samples: int, max_working_bytes: int,
                        overlap_samples: int = 0, window: str = "hann",
                        detrend_mean: bool = False, batch_segments: int = 8,
                        workers: int = 1, cancel=None) -> WelchEstimate:
    """Compute one-sided Welch CSD via NumPy FFT and a streaming native reducer.

    The explicit budget covers native numeric state/output (including the
    Python return buffer) and two coefficient-batch buffers during serialization.
    It excludes input samples, one-segment FFT/detrend temporaries, FFT library
    workspace, final schema validation and allocator/OS overhead. It is not
    a process RSS limit. The binding is optional and receives immutable bytes;
    NumPy-to-bytes conversion is a deliberate copy, not a zero-copy claim.
    Cancellation is cooperative at native segment boundaries.
    """
    try:
        from gw_rust_native import CsdReducer
    except ImportError as exc:
        raise ImportError("install the pinned gw-rust-native extension for this backend") from exc

    if (type(max_working_bytes) is not int or max_working_bytes <= 0
            or type(batch_segments) is not int or batch_segments <= 0
            or type(workers) is not int or workers <= 0):
        raise ValueError("working byte budget, batch size and workers must be positive integers")

    plan = _prepare_welch(samples, sample_axis, channels, amplitude_unit,
                          segment_samples=segment_samples, overlap_samples=overlap_samples,
                          window=window, detrend_mean=detrend_mean)
    bins = plan.segment_samples//2+1
    n = len(plan.channels)
    batch = min(batch_segments, plan.count)
    input_bytes = batch*bins*n*np.dtype("<c16").itemsize
    serialization_bytes = 2*input_bytes
    if serialization_bytes >= max_working_bytes:
        raise MemoryError("coefficient batches exceed native working byte budget")

    reducer = CsdReducer(plan.count, bins, n, workers,
                         max_working_bytes-serialization_bytes)
    coefficients = plan.coefficients()
    for start in range(0, plan.count, batch):
        if cancel is not None and cancel.cancelled:
            raise RuntimeError("native Welch reduction cancelled")
        count = min(batch, plan.count-start)
        block = np.empty((count, bins, n), dtype="<c16")
        for i in range(count):
            block[i] = next(coefficients)
        encoded = block.tobytes(order="C")
        del block
        reducer.add_batch(encoded, count, len(encoded), cancel)
        del encoded
    result = np.frombuffer(reducer.finish(), dtype="<c16").reshape(bins,n,n).copy()
    return plan.estimate(result)
