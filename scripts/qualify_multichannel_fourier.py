# SPDX-License-Identifier: GPL-3.0-only
"""Independent stationary delayed-latent multichannel AR(1) qualification."""
import json
import time

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.multichannel_fourier import MultichannelFourierContract, multichannel_fourier_model


def qualify(rho, overlap, window, detrend, seed):
    n, segments, bins = 12, 3, (1,3,5)
    step=n-overlap
    length=n+(segments-1)*step
    channels=("synthetic-A","synthetic-E","synthetic-T")
    g=FourierGeometry(EmpiricalSampling(SampleAxis(float(n),length),n,overlap,
                                        segments,0,window,detrend),bins)
    contract=MultichannelFourierContract(g,channels,Observable.STRAIN,
                                         ("cal-a","cal-e","cal-t"),
                                         "stationary delayed latent Gaussian fixture")
    mix=np.array([[1.,0.,0.],[.2,.9,0.],[.1,-.2,1.]])
    delay=np.array([[0.,0.,0.],[.5,0.,0.],[0.,-.4,0.]])
    scale=np.array([1e-22,2e-18,3e-25])
    # Analytic lag construction independent of the recurrence simulation.
    lag=np.array([rho**h*(mix@mix.T+delay@delay.T)
                  +rho**abs(h-1)*(mix@delay.T)+rho**(h+1)*(delay@mix.T)
                  for h in range(length)])*scale[:,None]*scale[None,:]
    model=multichannel_fourier_model(lag,contract,model_id="delayed stationary AR1",
                                      max_working_bytes=16_000_000,max_terms=40_000_000)
    covariance=model.covariance
    d=np.sqrt(np.diag(covariance))
    correlation=covariance/d[:,None]/d[None,:]
    factor=np.linalg.cholesky(correlation)
    w=np.ones(n) if window=="boxcar" else .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w/=np.linalg.norm(w)
    rng=np.random.default_rng(seed)
    cov_batches, quad_mean, quad_var=[],[],[]
    batches,trials=32,512
    for _ in range(batches):
        u=rng.standard_normal((trials,length+1,3))
        for t in range(1,length+1):
            u[:,t,:]=rho*u[:,t-1,:]+np.sqrt(1-rho*rho)*u[:,t,:]
        x=(u[:,1:,:]@mix.T+u[:,:-1,:]@delay.T)*scale
        chunks=[]
        for s in range(segments):
            v=x[:,s*step:s*step+n,:]
            if detrend:
                v=v-v.mean(axis=1,keepdims=True)
            z=np.fft.rfft(v*w[None,:,None],axis=1)[:,bins,:].transpose(0,2,1)
            chunks.append(np.stack((z.real,z.imag),axis=-1))
        z=np.stack(chunks,axis=1).reshape(trials,-1)/d
        cov_batches.append(np.cov(z,rowvar=False,ddof=1))
        q=np.sum(np.linalg.solve(factor,z.T)**2,axis=0)
        quad_mean.append(q.mean())
        quad_var.append(q.var(ddof=1))
    cov_batches=np.asarray(cov_batches)
    se=cov_batches.std(axis=0,ddof=1)/np.sqrt(batches)
    max_cov_se=float(np.max(abs(cov_batches.mean(axis=0)-correlation)/se))
    def discrepancy(values,expected):
        a=np.asarray(values)
        return float(abs(a.mean()-expected)/(a.std(ddof=1)/np.sqrt(batches)))
    dimension=contract.dimension
    mean_se=discrepancy(quad_mean,dimension)
    var_se=discrepancy(quad_var,2*dimension)
    assert max(max_cov_se,mean_se,var_se)<6.
    channel_index=np.array([channels.index(row[1]) for row in contract.row_labels])
    within=np.where(channel_index[:,None]==channel_index[None,:],correlation,0.)
    loss=.5*(np.linalg.slogdet(within)[1]-np.linalg.slogdet(correlation)[1]
             +np.trace(np.linalg.solve(within,correlation))-dimension)
    return dict(rho=rho,nfft=n,overlap=overlap,window=window,detrend=detrend,
                independent_trials=batches*trials,dimension=dimension,
                max_covariance_standard_errors=max_cov_se,mahalanobis_mean=float(np.mean(quad_mean)),
                mahalanobis_variance=float(np.mean(quad_var)),mahalanobis_mean_se=mean_se,
                mahalanobis_variance_se=var_se,
                max_abs_cross_channel_correlation=float(np.max(abs(correlation-within))),
                channel_independence_expected_nll_loss_nats=float(loss))


def run():
    start=time.perf_counter()
    cases=[qualify(.65,0,"boxcar",False,2026122903),
           qualify(-.5,6,"hann",True,2026122904)]
    return dict(model="three real delayed latent stationary Gaussian AR(1) channels",
                cases=cases,runtime_s=time.perf_counter()-start)


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
