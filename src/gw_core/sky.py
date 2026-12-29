# SPDX-License-Identifier: GPL-3.0-only
"""Detector-neutral solid-angle and transverse polarization quadrature."""
from dataclasses import dataclass
import hashlib

import numpy as np


@dataclass(frozen=True, eq=False)
class SkyQuadrature:
    """Propagation vectors k, right-handed transverse u,v; weights in sr.

    frame_id names the Cartesian frame shared with the geometry. A generic
    local_cartesian identifier does not establish a physical sky transform.
    The two tensor polarizations obey e+=uu-vv and ex=uv+vu.
    """
    k: np.ndarray
    u: np.ndarray
    v: np.ndarray
    weights: np.ndarray
    frame_id: str = "local_cartesian"

    def __post_init__(self):
        raw=(self.k,self.u,self.v,self.weights)
        if (any(np.iscomplexobj(a) for a in raw)
                or not isinstance(self.frame_id,str) or not self.frame_id.strip()):
            raise ValueError("real quadrature and explicit frame label required")
        k,u,v,w=(np.array(a,dtype=float,copy=True) for a in raw)
        if (k.ndim!=2 or k.shape[1]!=3 or len(k)==0 or u.shape!=k.shape
                or v.shape!=k.shape or w.shape!=(len(k),)
                or not all(np.isfinite(a).all() for a in (k,u,v,w))
                or np.any(w<=0) or not np.isclose(w.sum(),4*np.pi,rtol=0,atol=1e-12)):
            raise ValueError("invalid solid-angle quadrature")
        frame=np.stack((u,v,k),axis=1)
        if (not np.allclose(frame@frame.swapaxes(1,2),np.eye(3),rtol=0,atol=1e-12)
                or not np.allclose(np.cross(u,v),k,rtol=0,atol=1e-12)):
            raise ValueError("right-handed orthonormal sky frames required")
        for name,a in zip(("k","u","v","weights"),(k,u,v,w)):
            a.setflags(write=False)
            object.__setattr__(self,name,a)

    @property
    def polarization_fractions(self):
        """One polarization's per-node fraction of total isotropic strain PSD."""
        return self.weights/(8*np.pi)

    def identity(self):
        """SHA-256 of exact ordered binary64 arrays and frame identity."""
        digest=hashlib.sha256()
        label=self.frame_id.encode("utf-8")
        digest.update(len(label).to_bytes(8,"little"))
        digest.update(label)
        digest.update(len(self.k).to_bytes(8,"little"))
        for array in (self.k,self.u,self.v,self.weights):
            digest.update(np.ascontiguousarray(array,dtype="<f8").tobytes())
        return digest.hexdigest()


def gauss_legendre_sky(n_mu: int,n_phi: int,*,frame_id="local_cartesian",
                       max_nodes=1000000) -> SkyQuadrature:
    """Tensor-product Gauss-Legendre mu=cos(theta), periodic azimuth nodes."""
    if (type(n_mu) is not int or type(n_phi) is not int or n_mu<2 or n_phi<3
            or type(max_nodes) is not int or max_nodes<1 or n_mu*n_phi>max_nodes):
        raise ValueError("invalid sky quadrature resolution or node budget")
    mu,w=np.polynomial.legendre.leggauss(n_mu)
    mu=np.repeat(mu,n_phi)
    phi=np.tile(2*np.pi*np.arange(n_phi)/n_phi,n_mu)
    rho=np.sqrt(1-mu**2)
    k=np.column_stack((rho*np.cos(phi),rho*np.sin(phi),mu))
    u=np.column_stack((-np.sin(phi),np.cos(phi),np.zeros_like(phi)))
    return SkyQuadrature(k,u,np.cross(k,u),np.repeat(w,n_phi)*2*np.pi/n_phi,frame_id)
