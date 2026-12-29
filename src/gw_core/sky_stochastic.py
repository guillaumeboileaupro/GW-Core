# SPDX-License-Identifier: GPL-3.0-only
"""Detector-neutral independent isotropic sky Fourier modes.

One-sided total strain PSD is summed over both polarizations and sky;
each ordered sky cell and polarization receives S_h*w/(8*pi).
"""
from dataclasses import dataclass, field
import hashlib

import numpy as np
from .contracts import FrequencyAxis, SampleAxis
from .sky import SkyQuadrature
from .stochastic import IndependentSpectrumSampler

DEFAULT_GRID_BYTES=64*1024**2
DEFAULT_LATENT_BYTES=64*1024**2


def _uint32(x):
    return type(x) is int and 0<=x<2**32


def _immutable(x):
    return np.frombuffer(np.ascontiguousarray(x,dtype="<f8").tobytes(),dtype="<f8")


@dataclass(frozen=True,eq=False)
class IndependentSkySampler:
    """One finite periodic latent rFFT grid with explicit independent RNG streams."""
    sample_axis: SampleAxis
    total_strain_psd: np.ndarray
    sky: SkyQuadrature
    root_seed: int
    spawn_prefix: tuple[int,...]=()
    max_grid_bytes: int=DEFAULT_GRID_BYTES
    frequencies: FrequencyAxis=field(init=False)
    sky_id: str=field(init=False)
    _sampler: IndependentSpectrumSampler=field(init=False,repr=False)
    _fractions: np.ndarray=field(init=False,repr=False)

    def __post_init__(self):
        if (not isinstance(self.sample_axis,SampleAxis) or self.sample_axis.sample_count<3
                or not isinstance(self.sky,SkyQuadrature)
                or len(self.sky.k)>1_000_000
                or type(self.root_seed) is not int or not 0<=self.root_seed<2**64
                or not isinstance(self.spawn_prefix,tuple) or len(self.spawn_prefix)>8
                or not all(_uint32(x) for x in self.spawn_prefix)
                or np.iscomplexobj(self.total_strain_psd)):
            raise ValueError("invalid latent sky grid, seed or namespace")
        n=self.sample_axis.sample_count
        # Bound known binary64 grid/template/per-node numeric arrays;
        # Python objects, caller buffers and library workspace are separate.
        if (type(self.max_grid_bytes) is not int
                or 160*(n//2+1)>self.max_grid_bytes):
            raise ValueError("latent grid/template budget exceeded")
        f=np.fft.rfftfreq(n,1/self.sample_axis.sample_rate_hz)
        p=np.asarray(self.total_strain_psd,dtype=float)
        if (p.shape!=f.shape or not np.isfinite(p).all() or np.any(p<0)
                or p[0]!=0 or (n%2==0 and p[-1]!=0)):
            raise ValueError("finite nonnegative interior PSD required; DC/even Nyquist zero")
        frequencies=FrequencyAxis(tuple(f))
        sampler=IndependentSpectrumSampler(frequencies,("plus","cross"),"strain",
                                           np.column_stack((p,p)),self.sample_axis)
        object.__setattr__(self,"frequencies",frequencies)
        object.__setattr__(self,"total_strain_psd",_immutable(p))
        object.__setattr__(self,"sky_id",self.sky.identity())
        object.__setattr__(self,"_fractions",_immutable(self.sky.polarization_fractions))
        object.__setattr__(self,"_sampler",sampler)

    def _identity(self,realization_id,node):
        if not _uint32(realization_id) or not _uint32(node) or node>=len(self._fractions):
            raise ValueError("invalid realization or sky node ID")
        return np.random.SeedSequence(self.root_seed,
                                      spawn_key=self.spawn_prefix+(realization_id,node))

    def draw_node(self,realization_id,node):
        """Unnormalized complex rFFT (full frequency grid, plus/cross)."""
        rng=np.random.Generator(np.random.PCG64(self._identity(realization_id,node)))
        return self._sampler.draw_fourier(rng)*np.sqrt(self._fractions[node])

    def draw_selected(self,realization_id,indices,*,max_latent_bytes=DEFAULT_LATENT_BYTES):
        """Pack selected positive interior bins in (frequency, sky, polarization) order.

        Numeric budget covers both complex cube and one same-size packed copy.
        The full one-node scratch is bounded separately by max_grid_bytes.
        """
        self._identity(realization_id,0)
        idx=np.asarray(indices)
        last=(self.sample_axis.sample_count-1)//2
        if (idx.ndim!=1 or not len(idx) or idx.dtype.kind not in "ui"
                or np.any(idx<1) or np.any(idx>last)
                or np.any(idx[1:]<=idx[:-1])):
            raise ValueError("ordered unique interior integer rFFT indices required")
        required=64*len(idx)*len(self._fractions)
        if type(max_latent_bytes) is not int or max_latent_bytes<required:
            raise ValueError("latent cube and packed copy exceed budget")
        out=np.empty((len(idx),len(self._fractions),2),complex)
        for node in range(len(self._fractions)):
            out[:,node]=self.draw_node(realization_id,node)[idx]
        return out

    def manifest(self,realization_id):
        self._identity(realization_id,0)
        return {
            "schema":"independent-isotropic-sky-v1","root_seed":self.root_seed,
            "spawn_prefix":list(self.spawn_prefix),"realization_id":realization_id,
            "rng":"NumPy PCG64/SeedSequence(root, spawn_prefix + (realization_id,node))",
            "numpy_version":np.__version__,
            "sample_rate_hz":self.sample_axis.sample_rate_hz,
            "sample_count":self.sample_axis.sample_count,
            "frame_id":self.sky.frame_id,"sky_sha256":self.sky_id,
            "sky_nodes":len(self._fractions),
            "total_strain_psd_sha256":hashlib.sha256(self.total_strain_psd.tobytes()).hexdigest(),
            "psd_convention":"total one-sided strain, summed sky and polarizations",
            "node_psd_fraction":"solid angle/(8*pi) per polarization",
        }
