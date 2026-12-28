# SPDX-License-Identifier: GPL-3.0-only
"""Separate-process numerical workload for wall time and peak-RSS comparison."""
import argparse
import json
import time

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.native_welch import welch_matrix_native
from gw_core.spectral_matrix import welch_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "native"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    samples, channels, segment, batch = 32768, 6, 256, 8
    rng = np.random.default_rng(2026)
    data = rng.normal(size=(samples, channels))
    axis = SampleAxis(64., samples)
    labels = tuple(f"channel{i}" for i in range(channels))
    kwargs = dict(segment_samples=segment, overlap_samples=segment//2)
    start = time.perf_counter()
    if args.backend == "numpy":
        out = welch_matrix(data, axis, labels, "normalized_strain", **kwargs)
    else:
        out = welch_matrix_native(data, axis, labels, "normalized_strain",
                                  **kwargs,max_working_bytes=64<<20,
                                  batch_segments=batch,workers=args.workers)
    elapsed = time.perf_counter()-start
    print(json.dumps({"backend": args.backend,"workers": args.workers,
                      "samples": samples,"channels": channels,
                      "segment_samples": segment,"segment_count": out.segment_count,
                      "native_batch_segments": batch if args.backend == "native" else None,
                      "elapsed_s": elapsed,
                      "integrated_trace": float(np.trace(out.spectrum.values,
                              axis1=1,axis2=2).real.sum()*axis.sample_rate_hz/segment)},
                     allow_nan=False))


if __name__ == "__main__":
    main()
