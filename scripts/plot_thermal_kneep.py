"""Compare no-spring SAOU KNEEP scores from raw data and conditional evaluation."""
import csv
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import Normalize

root=Path("thermal_elu")
modes=["global","site"]
seeds=[s for s in [5,6,7] if all((root/f"{mode}_{s}_paired.npz").exists() for mode in modes)]
if not seeds: raise RuntimeError("No paired runs")
labels=["Stationary theory","KNEEP   /   global scale","KNEEP   /   site scale"]
colors=["#152b47","#b84a26","#007f75"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.right":False,
                     "axes.spines.top":False,"text.color":"#152b47","axes.labelcolor":"#152b47",
                     "xtick.color":"#364b61","ytick.color":"#364b61","axes.edgecolor":"#a2b5c0",
                     "axes.titleweight":"bold","pdf.fonttype":42})
def profile(a):
    return np.mean([np.rot90(a,k,axes=(-2,-1))[...,24:40,4:28].mean(axis=-2) for k in range(4)],axis=0)

def sym(a):
    return np.mean([np.rot90(v,k) for v in (a,a.T) for k in range(4)],axis=0)

with np.load(root/f"global_{seeds[0]}.npz") as data:
    truth=data["truth"]
    temp=data["T"]
    dt=float(data["dt"])
assert np.allclose(truth,np.load("thermal_square/k0.npz")["ep"])
y,x=np.indices(truth.shape)
d=np.maximum(abs(x-31.5),abs(y-31.5))-16
side=(np.minimum(abs(x-31.5),abs(y-31.5))<8)
regions={"cold_bulk":d>=8,"hot_bulk":d<=-8,"cold_edge":(d==.5)&side,
         "hot_edge":(d==-.5)&side,"inner_corner":(abs(x-31.5)==15.5)&(abs(y-31.5)==15.5)}
raw=[]; cond=[]; paired=[]; curves=[]
def summary(a):
    return [a.sum(),np.sqrt(np.mean((a-truth)**2)),np.corrcoef(a.ravel(),truth.ravel())[0,1],
            *[a[mask].mean() for mask in regions.values()]]
with (root/"scores.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["normalization","seed","selected_step","evaluation","total_rate","map_RMSE","map_r",*regions])
    w.writerow(["theory","","","continuous",*summary(truth)])
    for mode in modes:
        r=[]; c=[]; ls=[]; p=[]
        for s in seeds:
            path=root/f"{mode}_{s}"
            model=torch.load(path.with_suffix(".pt"),weights_only=True,map_location="cpu")
            with np.load(path.with_suffix(".npz")) as v:
                r.append(v["raw"].sum(0))
                c.append(v["conditional"].sum(0))
                np.testing.assert_allclose(v["rates"].mean(0,dtype=np.float64),[r[-1].sum(),c[-1].sum()],rtol=2.e-5)
            with np.load(root/f"{mode}_{s}_paired.npz") as v:
                p.append(v["maps"].sum(0))
            ls.append(model["val"])
            for a,tag in [(p[-1],"paired"),(r[-1],"raw"),(c[-1],"conditional")]:
                w.writerow([mode,s,model["best"],tag,*summary(a)])
        paired.append(np.array(p)); raw.append(np.array(r)); cond.append(np.array(c)); curves.append(np.array(ls))
        for a,tag in [(np.mean(p,0),"paired"),(np.mean(r,0),"raw"),(np.mean(c,0),"conditional")]:
            w.writerow([mode,"mean","",tag,*summary(a)])
            print(mode,tag,np.round(summary(a),7))
iters=model["history"]
with (root/"profile.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["distance_hot_positive","theory","global_raw","site_raw","global_cond","site_cond","global_paired","site_paired"])
    w.writerows(zip(np.arange(24)-11.5,profile(truth),*[profile(a.mean(0)) for a in raw+cond+paired]))
def frame(title,subtitle):
    fig=plt.figure(figsize=(13.2,8.5))
    fig.text(.058,.94,title,fontsize=21,fontweight="bold")
    fig.text(.058,.896,subtitle,fontsize=11)
    return fig

def heat(fig,ims,names,norm,cmap="magma"):
    for i,(a,name) in enumerate(zip(ims,names)):
        ax=fig.add_axes([.055+.29*i,.43,.254,.394])
        h=ax.imshow(a*1000,cmap=cmap,norm=norm,origin="lower",interpolation="nearest")
        ax.set_title(name,loc="left",fontsize=12,pad=9)
        ax.set_xticks([0,16,32,48,63]); ax.set_yticks([0,16,32,48,63])
        ax.tick_params(length=2,labelsize=9)
    cb=fig.colorbar(h,cax=fig.add_axes([.908,.43,.012,.394]))
    cb.ax.tick_params(labelsize=9)
    cb.set_label("EP rate per site  ($\\times 10^{-3}$)",labelpad=6)
def curve(ax,arr,location=True):
    axis=np.arange(24)-11.5
    ax.axvspan(-12,0,color="#eaf4fc")
    ax.axvspan(0,12,color="#fff2e7")
    ax.axvline(0,color="#697d86",linestyle=":",lw=1)
    for i,a in enumerate([truth[None],*arr]):
        v=1000*profile(a)
        ax.plot(axis,v.mean(0),color=colors[i],label=["Theory","Global","Site"][i],lw=1.8,marker=[None,"o","s"][i],ms=3.8)
        if i and len(v)>1:
            ax.fill_between(axis,v.min(0),v.max(0),color=colors[i],alpha=.13,lw=0)
    ax.set_xlim(-12,12)
    ax.set_xticks(np.arange(-12,13,4))
    ax.set_xlabel("Distance to edge  (negative outside, positive inside)")
    ax.set_ylabel("Rate  ($\\times 10^{-3}$)")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if location:
        ax.legend(ncol=3,frameon=False,loc="lower center",bbox_to_anchor=(.5,-.52))

def save(fig,name,pdf):
    pdf.savefig(fig)
    fig.savefig(root/f"{name}.png",dpi=165)
    fig.savefig(root/f"{name}_check.png",dpi=72)
    plt.close(fig)
with PdfPages(root/"thermal_kneep.pdf") as pdf:
    fig=frame("KNEEP   /   Entropy production at the thermal interface",
        f"No springs   /   64 × 64   /   T = 3 inside, T = 1 outside   /   {len(seeds)} training seeds   /   Per-site input normalization")
    b=paired[1].mean(0)
    heat(fig,[truth,b,sym(b)],["Stationary theory","KNEEP   /   direct scores","KNEEP   /   symmetrized"],Normalize(15.3,20.5))
    ax=fig.add_axes([.072,.119,.505,.22])
    ax.set_title("Straight-edge profile",loc="left",size=11)
    axis=np.arange(24)-11.5
    ax.axvspan(-12,0,color="#eaf4fc")
    ax.axvspan(0,12,color="#fff2e7")
    ax.axvline(0,color="#697d86",linestyle=":",lw=1)
    v=profile(paired[1])*1000
    ax.plot(axis,profile(truth)*1000,color=colors[0],lw=1.8,label="Theory")
    ax.plot(axis,v.mean(0),color=colors[2],marker="o",ms=4,lw=1.7,label="KNEEP")
    ax.fill_between(axis,v.min(0),v.max(0),color=colors[2],alpha=.18,lw=0)
    ax.set_xlim(-12,12)
    ax.set_xticks(np.arange(-12,13,4))
    ax.set_xlabel("Distance to edge  (negative outside, positive inside)")
    ax.set_ylabel("Rate  ($\\times 10^{-3}$)")
    ax.legend(frameon=False,loc="upper right")
    fig.text(.64,.32,"Direct evaluation",size=12,weight="bold")
    fig.text(.64,.278,"131,072 initial states with paired innovations ±η.",fontsize=10)
    fig.text(.64,.242,"No ground-truth force enters the KNEEP score.",fontsize=10)
    fig.text(.64,.19,"The right map averages rotations and reflections.",fontsize=10)
    fig.text(.64,.154,"The profile averages the central 16 sites of each side.",fontsize=10)
    fig.text(.64,.118,"Shading spans the training seeds.",fontsize=10)
    fig.text(.64,.082,"All three panels share the same scale.",fontsize=10)
    save(fig,"boundary",pdf)
    for arr,name,title,note in [
        (paired,"direct","KNEEP   /   Input normalization","Paired test innovations. Scores use the ELU model and data only."),
        (cond,"recovery","KNEEP   /   Conditional evaluation","Diagnostic estimate using the exact OU conditional increment mean.")]:
        fig=frame(title,
            f"No springs   /   64 × 64 lattice   /   T = 3 in the central 32 × 32 square, T = 1 outside   /   {len(seeds)} training seeds")
        estimates=[truth,*[v.mean(0) for v in arr]]
        limits=1000*np.array([np.min(estimates),np.max(estimates)])
        heat(fig,estimates,labels,Normalize(np.floor(limits[0]*2)/2,np.ceil(limits[1]*2)/2))
        ax=fig.add_axes([.072,.126,.465,.213])
        ax.set_title("Straight-edge profile   /   range across seeds",loc="left",size=11)
        curve(ax,arr)
        ax=fig.add_axes([.616,.126,.33,.213])
        ax.set_title("Integrated EP rate",loc="left",size=11)
        totals=[truth.sum(),*[a.sum((-1,-2)).mean() for a in arr]]
        ax.barh([2,1,0],totals,height=.52,color=colors)
        ax.set_yticks([2,1,0],["Theory","Global","Site"])
        ax.set_xlim(0,1.22*max(totals))
        for i,v in enumerate(totals):
            ax.text(v+1,2-i,f"{v:.2f}",va="center",size=11)
        fig.text(.612,.058,note,size=9)
        fig.text(.612,.034,"Training used sampled pairs only. All maps share one color scale.",size=9)
        save(fig,name,pdf)
    fig=frame("KNEEP   /   Raw test transitions","131,072 independent pairs   /   dt = 0.002   /   No analytic drift or stationary score used in these estimates")
    a,b=[v.mean(0) for v in raw]
    heat(fig,[a,b,sym(b)],["Global scale","Site scale","Site scale   /   eight symmetries"],Normalize(-20,55),"viridis")
    ax=fig.add_axes([.072,.126,.46,.213])
    curve(ax,raw)
    ax.set_title("Raw profile along four straight edges",loc="left",size=11)
    ax=fig.add_axes([.616,.126,.33,.213])
    for i,v in enumerate(curves):
        ax.plot(iters,v.mean(0),lw=2,color=colors[i+1],label=["Global","Site"][i])
        ax.fill_between(iters,v.min(0),v.max(0),color=colors[i+1],alpha=.15)
    ax.legend(frameon=False)
    ax.set_title("Validation loss",loc="left",size=11)
    ax.set_xlabel("Training updates")
    fig.text(.61,.032,"Raw maps use a wider scale. Values outside the limits saturate.",size=9)
    save(fig,"sampled",pdf)

