"""KNEEP branch means from kneep_lam-1 versus effective ISO lambda and total."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

root = Path("../therm_lam1")
d = root/"iso_kneep"
spec = np.loadtxt(root/"spectra.csv",delimiter=",",skiprows=1)
tot = np.loadtxt(root/"epr_recovery_vs_g.csv",delimiter=",",skiprows=1)[:8]
g = np.arange(8)*.001
np.testing.assert_allclose(tot[:,0],g)
kn,ke = np.zeros((2,8,6))
local,nl = np.zeros((2,8,3,7))
full = []
for i,x in enumerate(g):
    rows = spec[np.isclose(spec[:,0],x)]
    np.testing.assert_array_equal(rows[:,1],np.arange(6))
    kn[i],ke[i] = rows[:,2],rows[:,3]
    with np.load(d/f"case{i}.npz") as f:
        lam = f["local"]
        for r,z in enumerate(lam.T):
            full.append([x,r,z.mean(),z.std(ddof=1)/np.sqrt(3)])
        local[i] = np.column_stack((lam[:,:6],lam[:,6:].sum(1)))
        nl[i] = f["nonlocal_bins"]
        print("replay",i,float(f["error"]))
np.testing.assert_allclose(kn.sum(1),tot[:,4])
allref = local+nl
np.testing.assert_allclose(allref.sum(2).mean(1),tot[:,3],rtol=1e-6,atol=1e-6)
lm,ns,avg = [v.mean(1) for v in (local,nl,allref)]
sem = lambda v: v.std(1,ddof=1)/np.sqrt(3)
def write(name,fields,rows):
    with (d/name).open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)
write("iso_full.csv","g R lambda lambda_sem",full)
write("spectra.csv","g R lambda lambda_sem nonlocal nonlocal_sem ref ref_sem kneep kneep_sem",
      [[g[i],r if r<6 else ">5",lm[i,r],sem(local)[i,r],ns[i,r],sem(nl)[i,r],avg[i,r],
        sem(allref)[i,r],kn[i,r] if r<6 else "",ke[i,r] if r<6 else ""] for i,r in np.ndindex(8,7)])
write("totals.csv","g lambda nonlocal active KNEEP KNEEP_over_active ISO_R2_over_R1 KNEEP_R2_over_R1 ISO_R3plus KNEEP_R3to5",
      np.column_stack((g,lm.sum(1),ns.sum(1),tot[:,3:5],tot[:,4]/tot[:,3],lm[:,2]/lm[:,1],kn[:,2]/kn[:,1],lm[:,3:].sum(1),kn[:,3:].sum(1))))
print("active vs KNEEP")
print((kn.sum(1)/avg.sum(1)).round(4))
print("lambda R=1,2,3 vs KNEEP")
print(np.column_stack([lm[:,1:4],kn[:,1:4]]).round(4))
teal,blue,orange = "#087566","#24478a","#c25925"
def style(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.22)
    ax.set_axisbelow(True)
    ax.axhline(0,color="#7e8794",lw=.7)
def save(fig,name):
    for ext in ("png","pdf"):
        fig.savefig(d/f"{name}.{ext}",dpi=150,bbox_inches="tight")
    plt.close(fig)
fig,axes=plt.subplots(2,4,figsize=(14,7),sharey=True)
fig.subplots_adjust(top=.80,bottom=.13,wspace=.12,hspace=.37)
for i,ax in enumerate(axes.flat):
    style(ax)
    ax.set_title(f"g = {g[i]:.3f}",weight="bold",fontsize=11)
    ax.bar(np.arange(6)-.19,lm[i,:6],.36,yerr=sem(local)[i,:6],color=teal,error_kw=dict(lw=1,capsize=2))
    ax.bar(np.arange(6)+.19,kn[i],.36,yerr=ke[i],color=blue,error_kw=dict(lw=1,capsize=2))
    ax.set_xticks(np.arange(6))
    if i%4==0:
        ax.set_ylabel("Signed EPR")
    if i>=4:
        ax.set_xlabel("Radius R")
axes[0,0].set_ylim(-.78,5.7)
fig.suptitle("ISO local activity vs. KNEEP branch spectrum",weight="bold",fontsize=16,y=.99)
fig.legend(handles=[Patch(color=teal,label="ISO effective lambda term"),Patch(color=blue,label="KNEEP branch (full dynamics)")],loc="upper center",bbox_to_anchor=(.5,.94),ncol=2,frameon=False)
fig.text(.5,.02,"Lorentzian AMB     /     lambda = -1, ell = 8, D = 0.01     /     Mean and SEM across three test trajectories",ha="center")
save(fig,"spectra")
fig,axes=plt.subplots(2,3,figsize=(13,7.4))
fig.subplots_adjust(top=.82,bottom=.13,wspace=.28,hspace=.36)
for j,ax in enumerate(axes.flat):
    style(ax)
    ax.set_title([f"R = {r}" for r in range(1,6)][j] if j<5 else "Total over all available radii",loc="left",weight="bold")
    for arr,color,marker,ls in [(lm,teal,"o","-"),(avg,orange,"x","--"),(kn,blue,"s","-")]:
        y=arr[:,j+1] if j<5 else arr.sum(1)
        ax.plot(np.arange(8),y,ls=ls,marker=marker,color=color,lw=1.6,ms=5)
    ax.set_xticks(range(8))
    if j>=3:
        ax.set_xlabel("g  (x 0.001)")
    if j%3==0:
        ax.set_ylabel("Signed EPR")
    if j in [0,1,5]:
        ax.set_ylim(bottom=min(line.get_ydata().min() for line in ax.lines[1:])*.88)
fig.suptitle("Radius-by-radius comparison across coupling strengths",weight="bold",fontsize=16,y=.98)
fig.legend(handles=[Line2D([],[],marker="o",color=teal,label="ISO lambda"),Line2D([],[],marker="x",ls="--",color=orange,label="ISO lambda + mediator"),Line2D([],[],marker="s",color=blue,label="KNEEP")],loc="upper center",bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
fig.text(.5,.016,"ISO uses input distance from the increment. Mediator products use outer source distance. Totals include the physical tail beyond R = 5.",ha="center",fontsize=9)
save(fig,"by_radius")

