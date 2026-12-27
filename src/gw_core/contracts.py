# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class SampleAxis:
    sample_rate_hz: float
    sample_count: int

    def __post_init__(self) -> None:
        if not isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive and finite")
        if type(self.sample_count) is not int or self.sample_count <= 0:
            raise ValueError("sample_count must be a positive integer")

    @property
    def duration_seconds(self) -> float:
        return self.sample_count / self.sample_rate_hz


@dataclass(frozen=True)
class FrequencyAxis:
    frequencies_hz: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.frequencies_hz:
            raise ValueError("frequency axis must not be empty")
        if any(not isfinite(f) or f < 0 for f in self.frequencies_hz):
            raise ValueError("frequencies must be finite and nonnegative")
        if any(b <= a for a, b in zip(self.frequencies_hz, self.frequencies_hz[1:])):
            raise ValueError("frequency axis must be strictly increasing")
