"""Stationary and finite-lag references; no trained parameters used."""
import numpy as np
import csv
import torch
from pathlib import Path
from saou_thermal_square import N,L,dt,realspace,make_annular_shells,tensor
torch.set_num_threads(2)
out=Path("thermal_spectra")
out.mkdir(exist_ok=True)
pos=torch.arange(N,device="cuda")
y,x=pos//L,pos%L
T=1.+2.*((y>=16)&(y<48)&(x>=16)&(x<48)).double()
idx=((y[:,None]-y)%L*L+(x[:,None]-x)%L).int()
dist=torch.maximum(torch.minimum(x,L-x),torch.minimum(y,L-y))[idx]
w=np.zeros((L,L))
for sh in make_annular_shells(range(1,5),[0.,.3,0.,.3]):
    for off,wt in zip(sh.offsets,sh.weights):
        w[off]+=sh.amplitude*wt
omega=torch.fft.fft2(tensor(w)).real.flatten()
temp=torch.fft.fft2(T.reshape(L,L),norm="forward").flatten()[idx]
def spec(K,A):
    v=(K.conj()*A).real
    return torch.stack([(v*(dist==i)).sum(1) for i in range(5)]+[(v*(dist>4)).sum(1)])
def fit_linear(C,A,scale):
    # Projection onto all shared complex-linear stencils of Chebyshev radius 4.
    offsets=torch.cartesian_prod(*[torch.arange(-4,5,device="cuda")]*2)
    r=offsets.abs().amax(1)
    nbr=((y[:,None]+offsets[:,0])%L)*L+(x[:,None]+offsets[:,1])%L
    h=A[pos[:,None],nbr]/(scale[:,None]*scale[nbr])
    v=C[nbr[:,:,None],nbr[:,None,:]]/(scale[nbr][:,:,None]*scale[nbr][:,None,:])
    G=((T/scale**2)[:,None,None]*v).sum(0)
    b=torch.linalg.solve(G,h.sum(0)[None,:],left=False)[0]
    contrib=(b.conj()*h).real
    return torch.stack([contrib[:,r==i].sum(1) for i in range(5)])

lam=-1+1j*omega
Cq=-4*temp/(lam[:,None]+lam.conj())
C=realspace(Cq)
A=realspace(lam[:,None]*Cq+2*temp)
K=torch.linalg.solve(C,A,left=False)/T[:,None]
truth=spec(K,A)
assert abs(truth.sum().item()-70.55069191486504)<1.e-7
# Under y_i=x_i/s_i, thermodynamic forces transform covariantly.
s=C.diagonal().real.sqrt()/2**.5
ss=s[:,None]*s
assert torch.allclose(spec(K*ss,A/ss),truth,atol=1.e-11)
maps={"continuous":truth,"linear_global":fit_linear(C,A,torch.ones_like(s)),
      "linear_site":fit_linear(C,A,s)}
# Finite-lag likelihood ratio, complex coordinates with circular variance.
lag=realspace(torch.exp(dt*lam)[:,None]*Cq)
mid=.5*C+.25*(lag+lag.mH)
cross=(lag-lag.mH)/(2*dt)
H=torch.linalg.solve(mid,cross,left=False)
sigma=2*C-lag-lag.mH-dt**2*H@cross.mH
F=4*dt*torch.linalg.solve(sigma,H)
maps["finite"]=spec(F,cross)
for key,a in maps.items():
    print(key,a.sum(1).cpu().numpy(),a.sum().item(),flush=True)
np.savez(out/"theory.npz",**{k:v.cpu().numpy().reshape(-1,L,L) for k,v in maps.items()})
# For the original P3 skew kernel, hot-to-cold excess relative to uniform T.
goal=2*omega.square().sum().item()
def rate(scale):
    g=-1+1j*omega*scale
    Ck=-4*temp/(g[:,None]+g.conj())
    f=realspace(g[:,None]*Ck*g.conj())
    return (f.diagonal().real/T-2).sum().item()
a,b=1.,.98
va,vb=rate(a),rate(b)
assert abs(va-truth.sum().item())<1.e-7
for i in range(6):
    a,b=b,b+(goal-vb)*(b-a)/(vb-va)
    va,vb=vb,rate(b)
    if abs(vb-goal)<1.e-9: break
assert abs(vb-goal)<1.e-8
print("common scale",b,"tuned P3",.6*b,.3*b,"rate",vb,"uniform target",goal)
with (out/"parameter_match.csv").open("w",newline="") as f:
    wri=csv.writer(f)
    wri.writerow(["scale","omega0","a1","a2","a3","a4","heterogeneous_EPR","original_uniform_EPR"])
    wri.writerow([b,.6*b,0.,.3*b,0.,.3*b,vb,goal])

