"""Check the Gaussian matching policy gradient for one server and one task."""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np

def main():
    theta=0.37
    sigma=0.20
    q_real=1.7
    q_null=-0.2
    n=1_000_000
    rng=np.random.default_rng(20261124)
    e=rng.normal(size=(n,2))
    chosen=(theta+sigma*e[:,0] > sigma*e[:,1])
    q=np.where(chosen,q_real,q_null)
    estimate=float(np.mean(q*e[:,0])/sigma)
    z=theta/(math.sqrt(2)*sigma)
    density=math.exp(-0.5*z*z)/math.sqrt(2*math.pi)
    exact=(q_real-q_null)*density/(math.sqrt(2)*sigma)
    standard_error=float(np.std(q*e[:,0]/sigma,ddof=1)/math.sqrt(n))
    result=dict(status='PASS' if abs(estimate-exact)<=5*standard_error else 'FAIL',
      theta=theta,sigma=sigma,q_real=q_real,q_null=q_null,samples=n,
      estimate=estimate,exact_gradient=exact,standard_error=standard_error,
      five_se_sigma=5*standard_error,
      note='Both real and null scores receive independent N(0,sigma^2) noise, so the closed form contains sqrt(2).')
    out=Path(__file__).resolve().parent/'gaussian_gradient_check.json'
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if result['status']!='PASS': raise SystemExit(1)
if __name__=='__main__': main()
