"""Empirical qualification of exact Welch relative covariance for iid real white noise."""
import json
import time

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.welch_statistics import white_gaussian_welch_moments


def empirical_batches(n,overlap,k,window,bins,seed,*,batches=32,trials_per_batch=512):
    """Independent Monte Carlo batches, no reused random records between cases."""
    step=n-overlap
    length=n+(k-1)*step
    w=np.ones(n) if window=="boxcar" else .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w/=np.linalg.norm(w)
    rng=np.random.default_rng(seed)
    mean=[]
    cov=[]
    # Unbiased second-moment estimator across each independent batch.
    for _ in range(batches):
        data=rng.normal(size=(trials_per_batch,length))
        average=np.zeros((trials_per_batch,len(bins)))
        for h in range(k):
            fft=np.fft.rfft(data[:,h*step:h*step+n]*w,axis=1)[:,bins]
            average+=abs(fft)**2/k
        mean.append(np.mean(average,axis=0))
        cov.append(np.cov(average,rowvar=False,ddof=1))
    return np.asarray(mean),np.asarray(cov)


def run():
    start=time.perf_counter()
    results=[]
    for i,(n,overlap,window) in enumerate(((32,0,"boxcar"),(32,16,"boxcar"),
                                           (32,0,"hann"),(32,16,"hann"),(33,24,"hann"))):
        k=8
        bins=(0,1,2,7,8,n//2)
        sampling=EmpiricalSampling(SampleAxis(float(n),n+(k-1)*(n-overlap)),
                                  n,overlap,k,0,window,False)
        exact=white_gaussian_welch_moments(sampling,bins,
            white_gaussian_assumption_id="independent synthetic real iid N(0,1)",
            max_working_bytes=100000,max_dft_terms=100000)
        means,covs=empirical_batches(n,overlap,k,window,bins,20261231+i)
        cov=covs.mean(axis=0)
        # Standard errors estimated from 32 independent batches; use a
        # conservative six-standard-error simultaneous regression check
        # rather than fit the tolerance to the realized errors.
        se=covs.std(axis=0,ddof=1)/np.sqrt(len(covs))
        discrepancy=np.max(abs(cov-exact.relative_covariance)/se)
        mean_se=means.std(axis=0,ddof=1)/np.sqrt(len(means))
        mean_z=np.max(abs(means.mean(axis=0)-1)/mean_se)
        assert discrepancy<6. and mean_z<6.
        def corr(c):
            d=np.sqrt(np.diag(c))
            return c/d[:,None]/d[None,:]
        results.append(dict(nfft=n,overlap=overlap,window=window,segments=k,
            selected_bins=list(bins),independent_trials=means.shape[0]*512,
            predicted_dof=exact.equivalent_dof.tolist(),
            empirical_dof=(2/np.diag(cov)).tolist(),
            predicted_interior_adjacent_corr=float(exact.correlation[3,4]),
            empirical_interior_adjacent_corr=float(corr(cov)[3,4]),
            max_covariance_standard_errors=float(discrepancy),max_mean_standard_errors=float(mean_z)))
    return dict(model="real iid zero-mean unit-variance Gaussian; no detrend",results=results,
                runtime_s=time.perf_counter()-start)


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
