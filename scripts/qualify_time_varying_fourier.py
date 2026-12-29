# SPDX-License-Identifier: GPL-3.0-only
"""Independent stationary-latent AR(1) simulation with nonstationary response."""
import json
import time

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.time_varying_fourier import (TimeVaryingFourierContract,SampledLinearResponseContract,
                                         time_varying_fourier_model)


def qualify(rho,overlap,window,detrend,seed):
    n,segments,bins=12,3,(1,3,5)
    step=n-overlap
    length=n+(segments-1)*step
    g=FourierGeometry(EmpiricalSampling(SampleAxis(float(n),length),n,overlap,
                                         segments,0,window,detrend),bins)
    o=TimeVaryingFourierContract(g,("output-A","output-E"),Observable.STRAIN,
                   ("cal-a","cal-e"),"explicit synthetic grid",5000,"zero-mean Gaussian fixture")
    c=SampledLinearResponseContract(o,("latent-1","latent-2"),Observable.STRAIN,
                                     (0,2),"time-dependent response fixture","stationary latent Gaussian")
    scales=np.array([1e-22,2e-22])
    a=np.arange(c.latent_samples)
    r=np.empty(c.lag_shape)
    r[:,0,0]=r[:,1,1]=rho**a
    r[:,0,1]=.6*rho**abs(a-1)
    r[:,1,0]=.6*rho**(a+1)
    r*=scales[:,None]*scales[None,:]
    # The explicit amplitude/cross-channel/tap variation is synthetic, not
    # a LISA TDI antenna or an ET instrument response.
    t=np.arange(length)*.37
    h=np.empty(c.response_shape)
    h[:,0,0,0]=1+.25*np.sin(t)
    h[:,0,1,1]=1-.2*np.cos(t)
    h[:,0,0,1]=.15*np.cos(t)
    h[:,0,1,0]=.12*np.sin(t)
    h[:,1,0,0]=.1*np.cos(t)
    h[:,1,0,1]=.25*np.sin(t)
    h[:,1,1,0]=.3*np.cos(t)
    h[:,1,1,1]=-.2*np.sin(t)
    budget=dict(max_working_bytes=16_000_000,max_terms=40_000_000)
    model=time_varying_fourier_model(r,h,c,model_id="exact varying taps",**budget)
    frozen=time_varying_fourier_model(r,np.broadcast_to(h[length//2],h.shape),c,
                                      model_id="midpoint frozen response",**budget)
    sd=np.sqrt(np.diag(model.covariance))
    cov=model.covariance/sd[:,None]/sd[None,:]
    cf=frozen.covariance/sd[:,None]/sd[None,:]
    chol=np.linalg.cholesky(cov)
    chol_frozen=np.linalg.cholesky(cf)
    d=o.dimension
    expected_loss=.5*(np.linalg.slogdet(cf)[1]-np.linalg.slogdet(cov)[1]
                     +np.trace(np.linalg.solve(cf,cov))-d)
    # Independent simulation: stationary u and v; x1=u(t), x2=.6*u(t-1)+.8*v(t).
    # Simulate one extra sample before the already explicit response prehistory.
    w=np.ones(n) if window=="boxcar" else .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w/=np.linalg.norm(w)
    rng=np.random.default_rng(seed)
    batches,trials=32,512
    covs,mahal_mean,mahal_var,losses=[],[],[],[]
    for _ in range(batches):
        u=rng.standard_normal((trials,c.latent_samples+1,2))
        for i in range(1,c.latent_samples+1):
            u[:,i,:]=rho*u[:,i-1,:]+np.sqrt(1-rho*rho)*u[:,i,:]
        x=np.stack((u[:,1:,0],.6*u[:,:-1,0]+.8*u[:,1:,1]),axis=-1)*scales
        y=np.zeros((trials,length,2))
        for j,delay in enumerate(c.delays):
            start=c.delays[-1]-delay
            y+=np.einsum("toa,bta->bto",h[:,j],x[:,start:start+length])
        zs=[]
        for s in range(segments):
            v=y[:,s*step:s*step+n]
            if detrend:v=v-v.mean(axis=1,keepdims=True)
            z=np.fft.rfft(v*w[None,:,None],axis=1)[:,bins,:].transpose(0,2,1)
            zs.append(np.stack((z.real,z.imag),axis=-1))
        z=np.stack(zs,axis=1).reshape(trials,-1)/sd
        covs.append(np.cov(z,rowvar=False,ddof=1))
        q=np.sum(np.linalg.solve(chol,z.T)**2,axis=0)
        qf=np.sum(np.linalg.solve(chol_frozen,z.T)**2,axis=0)
        ll_diff=.5*(np.linalg.slogdet(cf)[1]-np.linalg.slogdet(cov)[1]+qf-q)
        mahal_mean.append(q.mean());mahal_var.append(q.var(ddof=1));losses.append(ll_diff.mean())
    covs=np.asarray(covs)
    cov_z=float(np.max(abs(covs.mean(axis=0)-cov)/(covs.std(axis=0,ddof=1)/np.sqrt(batches))))
    def zscore(values,expected):
        a=np.asarray(values)
        return float(abs(a.mean()-expected)/(a.std(ddof=1)/np.sqrt(batches)))
    mean_z=zscore(mahal_mean,d)
    var_z=zscore(mahal_var,2*d)
    loss_z=zscore(losses,expected_loss)
    assert max(cov_z,mean_z,var_z,loss_z)<6.
    return dict(rho=rho,nfft=n,overlap=overlap,window=window,detrend=detrend,
                trials=batches*trials,dimension=d,max_covariance_se=cov_z,
                mahalanobis_mean=float(np.mean(mahal_mean)),mahalanobis_variance=float(np.mean(mahal_var)),
                mahalanobis_mean_se=mean_z,mahalanobis_variance_se=var_z,
                frozen_response_expected_loss_nats=float(expected_loss),
                frozen_response_measured_loss_nats=float(np.mean(losses)),frozen_response_loss_se=loss_z)


def run():
    start=time.perf_counter()
    cases=[qualify(.65,0,"boxcar",False,2026122906),qualify(-.5,6,"hann",True,2026122907)]
    return dict(model="stationary latent Gaussian drivers with a time-dependent real causal tap response",
                results=cases,runtime_s=time.perf_counter()-start)


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
