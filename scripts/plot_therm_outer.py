"""Whole-box, solver convention. Last reference bin collects all R > 5."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

d = Path("../therm_lam1/outer")
fig,axes = plt.subplots(3,4,figsize=(13,9),sharey="row")
rows = []
blue,teal,orange = "#245492","#087e70","#cf5325"
for col,i in enumerate([0,1,2,5]):
    ref = np.load(d/f"ref{i}.npy").T
    pred = np.full_like(ref,np.nan)
    for r in range(6):
        f = d.parent/f"gpu64/{i}_{r}.npy"
        if f.exists():
            pred[r] = np.load(f).mean(0,dtype=np.float64)
    dr,dp = [np.diff(v,axis=0,prepend=0.) for v in [ref,pred]]
    for r in range(7):
        row = [i/1000,str(r) if r<6 else ">5"]
        for v in [ref,dr,pred,dp]:
            row.extend([v[r].mean(),v[r].std(ddof=1)/np.sqrt(3)])
        rows.append(row)
    a,b,c = axes[:,col]
    a.set_title(f"g = {i/1000:.3f}",weight="bold")
    for v,color in [(ref,teal),(pred,blue)]:
        a.errorbar(range(6),v[:6].mean(1),v[:6].std(1,ddof=1)/np.sqrt(3),color=color,fmt="o-",capsize=2)
    a.axhline(ref[-1].mean(),ls=":",color="#313b45")
    b.bar(np.arange(6)-.19,dr[:6].mean(1),.38,color=teal)
    b.bar(np.arange(6)+.19,dp[:6].mean(1),.38,color=blue)
    if i==5:
        a.scatter(5,pred[5].mean(),color=orange,zorder=5)
        b.patches[-1].set_color(orange)
    if i==2:
        for ax in [a,b]:
            ax.axvspan(4.6,5.4,color="#e2e6ec")
    y = dr[1:].mean(1)
    c.bar(range(1,7),y,color=teal,width=.68)
    c.errorbar(range(1,7),y,dr[1:].std(1,ddof=1)/np.sqrt(3),fmt="none",color="#374151",capsize=2)
    for ax in [a,b,c]:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
        ax.axhline(0,lw=.6,color=".5")
        ax.set_xticks(range(6))
    c.set_xticks(range(1,7),["1","2","3","4","5",">5"])
    c.set_xlabel("Chebyshev radius R")
for ax,name in zip(axes[:,0],["Cumulative EPR","EPR increment","Nonlocal reference only"]):
    ax.set_ylabel(name)
fig.subplots_adjust(top=.84,bottom=.11,wspace=.13,hspace=.26)
fig.suptitle("Lorentzian AMB   /   Outer-shell assignment of gradient cross terms",fontsize=16,y=.98)
fig.legend([Line2D([],[],color=t,lw=3,ls=l) for t,l in [(teal,"-"),(blue,"-"),("#313b45",":"),(orange,"-")]],["Reference","ThermForceNEEP","Full active EPR","Near-zero fit"],loc="upper center",bbox_to_anchor=(.5,.946),ncol=4,frameon=False)
fig.text(.5,.022,"Local lambda term at R = 0   |   Gray = pending   |   Error bars = SEM across 3 trajectories   |   Bottom row omits local term",ha="center")
for ext in ["png","pdf"]:
    fig.savefig(d/f"comparison.{ext}",dpi=140)
with (d/"comparison.csv").open("w",newline="") as f:
    w = csv.writer(f)
    w.writerow(["g","R","ref","ref_sem","dref","dref_sem","cnn","cnn_sem","dcnn","dcnn_sem"])
    w.writerows(rows)
