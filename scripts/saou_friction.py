"""Stationary two-temperature SAOU, physical friction convention.
G dz = (-I + iW)z dt + sqrt(2GT) dB, complex z with both components even.
No spring interactions. Covariance solved in complex coordinates.
"""
import numpy as np
from pathlib import Path
import csv
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out=Path("friction")
out.mkdir(exist_ok=True)
L=64
N=L**2
x=torch.arange(N,device="cuda")
Y,X=x//L,x%L
hot=(X>=16)&(X<48)&(Y>=16)&(Y<48)
T=1.+hot.double()*2
dist=torch.maximum(torch.minimum(X,L-X),torch.minimum(Y,L-Y))
w=(dist==2).double()*.3/16+(dist==4).double()*.3/32
W=w[((Y[:,None]-Y)%L)*L+(X[:,None]-X)%L]
wh=torch.fft.fft2(w.reshape(L,L))
def apply(c):
    a=c.T.contiguous().reshape(N,L,L)
    return torch.fft.ifft2(wh*torch.fft.fft2(a)).reshape(N,N).T.contiguous()
def solve(g):
    # C = E[z z*]. Right-multiply the Lyapunov equation by G, left-multiply by G.
    base=torch.diag(2*T)
    c=base.to(torch.complex128)
    den=g[:,None]+g
    for step in range(120):
        wc=apply(c)
        tmp=1j*wc*g
        cn=base+(tmp+tmp.mH)/den
        if (cn-c).abs().max()<1.e-12:
            break
        c=cn
    J=(-c+1j*wc)/g[:,None]+torch.diag(2*T/g)
    residual=(J+J.mH).abs().max().item()
    assert residual<1.e-10
    V=torch.linalg.solve(c,J,left=False)
    ep=(V.conj()*J).real.sum(1)*g/T
    q=(W*J.imag).sum(1)-J.diagonal().real
    assert (ep.sum()-(q/T).sum()).abs()<1.e-7
    print("fixed-point steps",step,"residual",residual,"largest off-diagonal",(c-torch.diag(c.diagonal())).abs().max().item())
    return ep,q

models={}
unit=2*W.square().sum().item()
print("uniform reference",unit)
for key,g in [("constant",torch.ones_like(T)),("proportional",T),("mild",1+.05*hot.double()),("inverse",1/T)]:
    ep,q=solve(g)
    models[key]=(g,ep,q)
    if key=="constant":
        assert abs(ep.sum().item()-70.55069191486504)<1e-7
    if key in ("proportional","mild"):
        factor=ep.sum().item()/unit
        models[key+"_matched"]=(g*factor,ep/factor,q/factor)
prev=2*T*(W.square()@T)
models["scaled_torque"]=(torch.ones_like(T),prev,T*prev)
d=torch.maximum((X-31.5).abs(),(Y-31.5).abs())-16
side=torch.minimum((X-31.5).abs(),(Y-31.5).abs())<8
def array(z):
    return z.cpu().numpy().reshape(L,L)
with (out/"rates.csv").open("w",newline="") as f:
    wr=csv.writer(f)
    wr.writerow(["model","gamma_cold","gamma_hot","total_ep","bulk_cold","edge_cold",
                 "edge_hot","bulk_hot","hot_bath_in","cold_bath_in"])
    for key,(g,e,q) in models.items():
        vals=[g[~hot][0],g[hot][0],e.sum(),e[d>=8].mean(),e[side&(d==.5)].mean(),e[side&(d==-.5)].mean(),
              e[d<=-8].mean(),q[hot].sum(),q[~hot].sum()]
        vals=[a.item() for a in vals]
        print(key,np.round(vals,7))
        wr.writerow([key,*vals])
np.savez(out/"fields.npz",T=array(T),**{k:np.stack([array(e),array(q)]) for k,(g,e,q) in models.items()})
fig,axes=plt.subplots(2,4,figsize=(16,7.1),gridspec_kw={"height_ratios":[1,.62]},layout="constrained")
for j,(key,name) in enumerate([("scaled_torque","Torque proportional to T"),("constant","Fixed torque and friction"),("proportional_matched","Friction proportional to T"),("mild_matched","5% higher friction inside")]):
    g,ep,q=models[key]
    a=array(ep)
    ax=axes[0,j]
    im=ax.imshow(a*1000,origin="lower",interpolation="nearest",cmap="magma")
    ax.set_title(name,fontsize=11,weight="bold",pad=10)
    ax.set_xticks([0,16,32,48,63]);ax.set_yticks([0,16,32,48,63])
    fig.colorbar(im,ax=ax,shrink=.82,format="%.1f")
    p=1000*a[24:40,6:26].mean(0)
    ax=axes[1,j]
    ax.axvspan(-10,0,color="#e4f2fa")
    ax.axvspan(0,10,color="#ffeddd")
    ax.plot(np.arange(20)-9.5,p,"o-",ms=3,color="#1b4458")
    ax.set_xlim(-10,10)
    ax.set_xlabel("Distance from edge (positive inside)")
    ax.set_title(f"Total EP rate = {ep.sum().item():.3f}",fontsize=11)
    ax.spines[["top","right"]].set_visible(False)
axes[1,0].set_ylabel("Local EP rate × 1000")
fig.suptitle("Stationary EP rates × 1000   /   local color scales   /   cold exterior T = 1, hot center T = 3",fontsize=14)
for ext in ["pdf","png"]:
    fig.savefig(out/f"friction.{ext}",dpi=170)
fig.savefig(out/"check.png",dpi=66)

