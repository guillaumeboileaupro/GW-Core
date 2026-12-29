# SPDX-License-Identifier: GPL-3.0-only
"""Controlled end-to-end dense/compact Fourier likelihood benchmark.

Run each backend in a separate process and record /usr/bin/time -v RSS.
No instrument-specific performance or real observational claim is made.
"""
import argparse
import json
import time

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.multichannel_fourier import (
    MultichannelFourierContract, observe_multichannel_fourier,
    multichannel_fourier_model, structured_multichannel_fourier_model,
)


def benchmark(backend, segments):
    n, rho = 8, .65
    length=n*segments
    geometry=FourierGeometry(EmpiricalSampling(SampleAxis(float(n),length),
                            n,0,segments,0,"boxcar",False),(1,3))
    contract=MultichannelFourierContract(geometry,("sim-A","sim-E","sim-T"),
                          Observable.STRAIN,("cal-a","cal-e","cal-t"),
                          "controlled finite stationary Gaussian fixture")
    mix=np.array([[1.,0.,0.],[.2,.9,0.],[.1,-.2,1.]])
    delay=np.array([[0.,0.,0.],[.5,0.,0.],[0.,-.4,0.]])
    scales=np.array([1e-22,2e-18,3e-25])
    r=np.array([rho**h*(mix@mix.T+delay@delay.T)
                +rho**abs(h-1)*(mix@delay.T)+rho**(h+1)*(delay@mix.T)
                for h in range(length)])*scales[:,None]*scales[None,:]
    u=np.random.default_rng(2026122905).standard_normal((length+1,3))
    for t in range(1,length+1):
        u[t]=rho*u[t-1]+np.sqrt(1-rho*rho)*u[t]
    x=(u[1:]@mix.T+u[:-1]@delay.T)*scales
    budget=dict(max_working_bytes=160_000_000,max_terms=8_000_000_000)
    obs=observe_multichannel_fourier(x,contract,**budget)
    build=structured_multichannel_fourier_model if backend=="structured" else multichannel_fourier_model
    start=time.perf_counter()
    model=build(r,contract,model_id="delayed latent AR1",**budget)
    build_s=time.perf_counter()-start
    start=time.perf_counter()
    nll=obs.nll(model,**budget)
    nll_s=time.perf_counter()-start
    packed=model.covariance_blocks if backend=="structured" else model.covariance
    return dict(backend=backend,segments=segments,rows_per_segment=contract.rows_per_segment,
                dimension=contract.dimension,sample_count=length,stored_covariance_bytes=packed.nbytes,
                input_hash=obs.used_samples_sha256,model_hash=model.cross_lags_sha256,
                nll=nll,model_build_s=build_s,nll_s=nll_s)


def compare(paths):
    records=[]
    for path in paths:
        with open(path,encoding="utf-8") as handle:
            records.append(json.load(handle))
    groups={}
    for record in records:
        groups.setdefault(record["segments"],{})[record["backend"]]=record
    results=[]
    for segments,pair in sorted(groups.items()):
        dense,structured=pair["dense"],pair["structured"]
        assert dense["input_hash"]==structured["input_hash"]
        assert dense["model_hash"]==structured["model_hash"]
        assert dense["dimension"]==structured["dimension"]
        delta=abs(dense["nll"]-structured["nll"])
        assert delta <= 5e-9*dense["dimension"]
        ratio=dense["stored_covariance_bytes"]/structured["stored_covariance_bytes"]
        assert ratio==segments
        results.append(dict(segments=segments,dimension=dense["dimension"],
            absolute_nll_discrepancy=delta,stored_covariance_reduction=ratio,
            dense_model_s=dense["model_build_s"],structured_model_s=structured["model_build_s"],
            dense_nll_s=dense["nll_s"],structured_nll_s=structured["nll_s"]))
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--backend",choices=("structured","dense"))
    parser.add_argument("--segments",type=int)
    parser.add_argument("--compare",nargs="+")
    args=parser.parse_args()
    if args.compare:
        result=compare(args.compare)
    else:
        if not args.backend or not args.segments or args.segments<1:
            parser.error("backend and positive segment count required")
        result=benchmark(args.backend,args.segments)
    print(json.dumps(result,indent=2))
