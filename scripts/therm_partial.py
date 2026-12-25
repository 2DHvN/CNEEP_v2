"""Plot completed ThermForceNEEP results only. Run inside therm_lam1."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = Path("gpu64")
ref = np.loadtxt("epr_recovery_vs_g.csv", delimiter=",", skiprows=1)
fig, axes = plt.subplots(2,4,figsize=(13,6.2),sharex=True,sharey="row")
rows = []
for col,i in enumerate([0,1,2,5]):
    a,b = axes[:,col]
    x = np.arange(6)
    vals = np.full((6,3),np.nan)
    for r in x:
        path = d/f"{i}_{r}.npy"
        if path.exists():
            v = np.load(path)
            assert v.shape == (100000,3) and np.isfinite(v).all()
            vals[r] = v.mean(0,dtype=np.float64)
    dif = np.diff(vals,axis=0,prepend=0.)
    active = np.load(d/f"{i}_ref.npy").mean()
    a.set_title(f"g = {i/1000:.3f}",fontweight="bold")
    a.axhline(active,color="#128273",lw=2,label="Active EPR (test)")
    a.axhline(ref[i,4],ls="--",color="#7864af",lw=1.8,label="KNEEP (reference)")
    a.errorbar(x,vals.mean(1),vals.std(1,ddof=1)/np.sqrt(3),fmt="o-",color="#154b80",capsize=3,label="ThermForceNEEP")
    b.axhline(0,color="#37465b",lw=.8)
    b.bar(x,dif.mean(1),color=["#dd6534" if i==5 and r==5 else "#337bb2" for r in x])
    for r in x:
        if not np.isfinite(vals[r,0]):
            for ax in (a,b):
                ax.axvspan(r-.42,r+.42,color="#e5e7eb")
            b.text(r,1,"pending",rotation=90,ha="center",fontsize=9)
            continue
        rows.append([i/1000,r,2*r+1,vals[r].mean(),dif[r].mean(),active,ref[i,4]])
    if i==5 and np.isfinite(vals[5,0]):
        a.scatter(5,vals[5].mean(),color="#dd6534",zorder=5)
        a.text(4.9,.58,"0.033",ha="right",color="#b74119")
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xticks(x)
        ax.set_xlim(-.55,5.55)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    b.set_xlabel("Radius R")
axes[0,0].set_ylabel("Test EPR")
axes[1,0].set_ylabel("Paired EPR increment")
axes[0,0].set_ylim(-.4,7)
fig.subplots_adjust(top=.79,bottom=.14,hspace=.16,wspace=.13)
fig.suptitle("Lorentzian AMB   /   Kernel spectra     |     "+str(len(rows))+" of 48 fits",fontsize=17,y=.975)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.925),ncol=3,frameon=False)
fig.text(.5,.022,"lambda = -1     |     ell = 8     |     D = 0.01     |     Error bars: SEM across 3 trajectories     |     Orange: near-zero fit",ha="center",fontsize=10)
for ext in ["png","pdf"]:
    fig.savefig("partial."+ext,dpi=145)
with open("partial.csv","w",newline="") as f:
    w = csv.writer(f)
    w.writerow(["g","R","size","EPR","increment","test_active","KNEEP_total"])
    w.writerows(rows)
