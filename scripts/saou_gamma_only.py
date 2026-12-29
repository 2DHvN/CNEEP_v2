"""Stationary isothermal SAOU, physical friction convention.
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

out=Path("gamma_only")
out.mkdir(exist_ok=True)
L=64
N=L**2
x=torch.arange(N,device="cuda")
Y,X=x//L,x%L
inside=(X>=16)&(X<48)&(Y>=16)&(Y<48)
T=torch.ones_like(x,dtype=torch.double)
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

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
d=torch.maximum((X-31.5).abs(),(Y-31.5).abs())-16
side=torch.minimum((X-31.5).abs(),(Y-31.5).abs())<8
masks=[d>=8,(d==.5)&side,(d==-.5)&side,d<=-8,(abs(X-31.5)==15.5)&(abs(Y-31.5)==15.5)]
data=[]
with (out/"rates.csv").open("w",newline="") as f:
    wr=csv.writer(f)
    wr.writerow(["gamma_in","quantity","total","outer_bulk","outer_edge","inner_edge","inner_bulk","inner_corner"])
    for gi in [1.,3.,1/3]:
        g=torch.where(inside,gi,1.).double()
        g[inside]=gi
        ep,q=solve(g)
        if gi==1:
            assert (ep-.016875).abs().max()<1.e-10
        baseline=torch.where(inside,ep[d<=-8].mean(),ep[d>=8].mean())
        for label,v in [("EP",ep),("bath",q),("excess",ep-baseline)]:
            row=[v.sum().item(),*[v[m].mean().item() for m in masks]]
            print(gi,label,np.round(row,8))
            wr.writerow([gi,label,*row])
        data.append(torch.stack([ep,q,ep-baseline,g]).cpu().numpy().reshape(4,L,L))
np.savez(out/"maps.npz",uniform=data[0],high=data[1],low=data[2],fields=["ep","bath","excess","friction"])
plt.rcParams.update({"font.size":10,"axes.spines.right":False,"axes.spines.top":False,
                     "axes.titleweight":"bold","text.color":"#142c40","axes.edgecolor":"#a8b7c4","pdf.fonttype":42})
with PdfPages(out/"gamma_only.pdf") as pdf:
    for page in (0,1):
        fig=plt.figure(figsize=(12.4,7.85))
        fig.text(.056,.932,["Local entropy production   /   friction contrast","Local EP and entropy delivered to the bath"][page],weight="bold",fontsize=19)
        fig.text(.056,.888,"Uniform T = 1     /     64 × 64 periodic lattice     /     P₃ = (0.6, 0, 0.3, 0, 0.3)     /     no springs     /     rates × 1000",fontsize=11)
        for j,(ep,q,ex,g) in enumerate(data[1:]):
            y=.51-.425*j
            fig.text(.052,y+.307,["A    Higher friction inside     γ in = 3,   γ out = 1","B    Lower friction inside     γ in = 1/3,   γ out = 1"][j],weight="bold",size=12)
            for k in (0,1):
                left=.052+.287*k
                ax=fig.add_axes([left,y,.187,.282])
                a=[ep,ex][k] if not page else [q,ep-q][k]
                lim=abs(a).max()*1000
                opt=dict(cmap="magma",vmin=0,vmax=lim*1.02) if not k else dict(cmap="RdBu_r",norm=TwoSlopeNorm(vcenter=0,vmin=-lim,vmax=lim))
                im=ax.imshow(1000*a,origin="lower",interpolation="nearest",**opt)
                ax.set_xticks([0,16,32,48,63]);ax.set_yticks([0,16,32,48,63])
                ax.tick_params(labelsize=8,length=2)
                ax.set_xlabel([["Local EP","Local EP minus bulk"],["Bath entropy","Local EP minus bath entropy"]][page][k],fontsize=10)
                cb=fig.colorbar(im,cax=fig.add_axes([left+.196,y,.011,.282]))
                cb.ax.tick_params(labelsize=8,length=2)
            ax=fig.add_axes([.672,y,.293,.282])
            ax.axvspan(-10,0,color="#e6f0fc"); ax.axvspan(0,10,color="#fff0de")
            ax.axvline(0,color="#667583",ls=":",lw=.9)
            for arr,col,tag,ls in [(ep,"#123f5d","Local EP","-"),(q,"#c35b2f","Bath entropy","--")][:page+1]:
                ax.plot(np.arange(20)-9.5,1000*arr[24:40,6:26].mean(0),ls=ls,marker="o",markersize=3,color=col,label=tag)
            ax.set_xlim(-10,10)
            ax.set_xlabel("Distance to edge (positive inside)")
            ax.set_ylabel("Rate per site × 1000")
            if page: ax.legend(frameon=False,fontsize=8)
            ax.text(.04,.92 if j else .08,f"Total EP rate = {ep.sum():.3f}",transform=ax.transAxes,fontsize=10)
        fig.text(.052,.014,["Each region uses its own bulk mean. Blue and red show decreases and increases relative to that mean. Color scales vary by row.","Local contributions differ even though their sums agree. Profiles average the middle 16 sites of a straight edge."][page],fontsize=9)
        pdf.savefig(fig)
        fig.savefig(out/f"map{page}.png",dpi=170)
        fig.savefig(out/f"check{page}.png",dpi=68)
        plt.close(fig)

