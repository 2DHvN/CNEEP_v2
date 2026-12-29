"""Thermal-square KNEEP recovery and convergence. Run after thermal_kneep and thermal_spectrum_reference."""
import numpy as np
import csv
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from pathlib import Path

out=Path("thermal_spectra")
root=Path("thermal_elu")
theory=np.load(out/"theory.npz")
target=theory["finite"]
stages=["initial","refit"]
modes=["global","site"]
seeds=[5,6,7]
x,y=np.meshgrid(np.arange(64)-31.5,np.arange(64)-31.5)
r=np.maximum(abs(x),abs(y))-16
side=np.minimum(abs(x),abs(y))<8
masks=[r>=8,r<=-8,(r==.5)&side,(r==-.5)&side,(abs(x)==15.5)&(abs(y)==15.5)]
def metrics(a):
    vals=a.sum((-2,-1))
    field=a.sum(0)
    c,h,ce,he,corner=[field[mask].mean() for mask in masks]
    return np.r_[field.sum(),vals[:5],vals[5:].sum(),c,h,ce,he,corner,ce-c,he-h,corner-h,
                 (ce-c+he-h)/2,np.mean((field-target.sum(0))**2)**.5]
names=["total","k0","k1","k2","k3","k4","tail","cold","hot","cold_edge","hot_edge","corner",
       "cold_rise","hot_rise","corner_rise","mean_rise","rmse"]
idx=[0,3,5,12,13,14,15]
reference=metrics(target)
def summary(a):
    return np.r_[a,100*a[idx]/reference[idx],100*a[0]/theory["continuous"].sum()]
maps=np.zeros((2,2,3,5,64,64))
history={}
records=[]
with (out/"rates.csv").open("w",newline="") as f, (out/"training.csv").open("w",newline="") as g:
    w=csv.writer(f)
    w.writerow(["stage","scale","seed",*names,*[names[j]+"_pct_dt" for j in idx],"total_pct_cont"])
    train=csv.writer(g)
    train.writerow(["stage","scale","seed","step","validation","selected"])
    for k in theory.files:
        w.writerow(["theory",k,"",*summary(metrics(theory[k]))])
    for t,stage in enumerate(stages):
        for i,mode in enumerate(modes):
            results=[]
            for j,seed in enumerate(seeds):
                name=f"{mode}_{seed}"+("_refit" if t else "")
                a=np.load(root/f"{name}_paired.npz")
                maps[t,i,j]=a["maps"]
                u=summary(metrics(a["maps"]))
                results.append(u)
                w.writerow([stage,mode,seed,*u])
                ck=torch.load(root/f"{name}.pt",weights_only=True,map_location="cpu")
                assert ck["history"][np.argmin(ck["val"])]==ck["best"]
                history[t,i,j]=ck
                for step,l in zip(ck["history"],ck["val"]):
                    train.writerow([stage,mode,seed,step,l,int(step==ck["best"])])
            m=np.mean(results,axis=0)
            sd=np.std(results,axis=0,ddof=1)
            for tag,v in [("mean",m),("sd",sd)]:
                w.writerow([stage,mode,tag,*v])
            print(stage,mode,"rates",m[:7].round(6),"recovery",m[17:].round(3),"SD",sd[17:].round(3))
    gains=np.empty_like(maps[:,1])
    for t,stage in enumerate(stages):
        results=[]
        for j,s in enumerate(seeds):
            path=root/("site_"+str(s)+("_refit" if t else "")+"_gain_paired.npz")
            gains[t,j]=np.load(path)["maps"]
            u=summary(metrics(gains[t,j]))
            results.append(u)
            w.writerow([stage,"site_gain",s,*u])
        w.writerow([stage,"site_gain","mean",*np.mean(results,0)])
        w.writerow([stage,"site_gain","sd",*np.std(results,0,ddof=1)])
np.savez_compressed(out/"maps.npz",initial_gain=gains[0],refit_gain=gains[1],initial_global=maps[0,0],initial_site=maps[0,1],
    refit_global=maps[1,0],refit_site=maps[1,1],finite=target,continuous=theory["continuous"])

colors=["#455a70","#cc6438","#008779"]
labels=["Theory","Global scale","Site scale"]
ink="#172d40"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.spines.right":False,
    "axes.spines.top":False,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
    "axes.edgecolor":"#adbdc8","axes.titleweight":"bold","axes.titlepad":10,"pdf.fonttype":42,
    "axes.axisbelow":True})
pdf=PdfPages(out/"comparison.pdf")
def save(fig,name):
    pdf.savefig(fig)
    fig.savefig(out/f"{name}.png",dpi=175)
    fig.savefig(out/f"{name}_check.png",dpi=75)
    plt.close(fig)
def page(title,note):
    f=plt.figure(figsize=(13.2,8.2))
    f.text(.063,.93,title,fontsize=21,weight="bold")
    f.text(.063,.882,note,fontsize=11)
    return f
def legend(f):
    f.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)],ncol=3,
             loc="upper right",bbox_to_anchor=(.965,.974),frameon=False)
def bar(ax,y,xx,labels_x,percent=False):
    for i,v in enumerate(y):
        b=xx+.255*(i-1)
        avg=v.mean(0)
        ax.bar(b,avg,.23,color=colors[i])
        if i:
            ax.errorbar(b,avg,v.std(0,ddof=1),fmt="none",color=ink,capsize=3,lw=1.1)
        for X,Y in zip(b,avg):
            if percent or Y>1:
                ax.text(X,Y+(5 if percent else 2.2),f"{Y:.1f}"+("%" if percent else ""),
                        ha="center",va="bottom",fontsize=9,color=colors[i],weight="bold")
    ax.axhline(0,color=ink,lw=.8)
    ax.set_xticks(xx,labels_x)
    ax.grid(axis="y",alpha=.25)
fig=page("Shell-resolved entropy production","Absolute-shell ELU KNEEP   /   no springs   /   T = 3 inside, T = 1 outside   /   mean ± SD across three training seeds")
legend(fig)
rates=maps.sum((-2,-1))
den=target.sum((-2,-1))[:5]
for t in range(2):
    ax=fig.add_axes([.065+.485*t,.457,.408,.33])
    ax.set_title(["A    Original training","B    After additional training"][t],loc="left")
    bar(ax,[den[None],*rates[t]],np.arange(5),[f"k={k}" for k in range(5)])
    ax.set_ylim(-.7,55)
    ax.set_ylabel("EP rate")
    ax=fig.add_axes([.065+.485*t,.115,.408,.22])
    sel=[3,5,0]
    values=np.array([[metrics(a)[sel] for a in z] for z in maps[t]])
    bar(ax,[np.full((1,3),100.),*(100*values/reference[sel])],np.arange(3),["k=2","k=4","Total"],True)
    ax.set_ylim(0,128)
    ax.set_ylabel("Recovery (%)")
fig.text(.064,.035,"Reference: exact log path ratio at Δt = 0.002. Percentages are omitted for shells with effectively zero theoretical rates.",fontsize=10)
save(fig,"spectra")

fig=page("Training and validation","The second stage starts at the best validation checkpoint from the first stage. Dots mark selected checkpoints.")
for t in range(2):
    for i in range(2):
        ax=fig.add_axes([.081+.482*t,.525-.398*i,.39,.264])
        if t: ax.axvspan(1000,2500,color="#eff3ef")
        for j in range(3):
            ck=history[t,i,j]
            xx=np.asarray(ck["history"])
            yy=np.asarray(ck["val"])
            ax.plot(xx,yy,lw=1.5,label=f"Seed {seeds[j]}",color=colors[j])
            ax.scatter([ck["best"]],[yy.min()],s=28,color=colors[j])
        lo=min(min(history[t,i,j]["val"]) for j in range(3))
        ax.set_ylim(lo-.00045,lo+(.010 if not t else .004))
        ax.set_title(f"{labels[i+1]}   /   "+["Original","Additional"][t],loc="left")
        ax.set_xlabel(["Update","Extra update"][t])
        ax.set_ylabel("Validation loss")
        ax.grid(alpha=.2)
        if not i and not t: fig.legend(*ax.get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.96,.98),ncol=3,frameon=False)
fig.text(.064,.025,"Lower is better. Axes zoom in on the minima. Shading marks fresh training pairs. Validation pairs are fixed throughout.",fontsize=10)
save(fig,"convergence")

def profile(a):
    return np.mean([np.rot90(a,k,axes=(-2,-1))[...,24:40,4:28].mean(-2) for k in range(4)],axis=0)
fig=page("Thermal boundary after further training","Direct KNEEP scores on 131,072 independent initial states, each with paired innovations. The same scale is used for all three maps.")
for i,m in enumerate([target.sum(0),*maps[1].sum(2).mean(1)]):
    ax=fig.add_axes([.048+.294*i,.422,.242,.39])
    im=ax.imshow(m*1000,origin="lower",cmap="magma",vmin=8,vmax=27,interpolation="nearest")
    ax.set_title(labels[i],loc="left")
    ax.set_xticks([0,16,32,48,63]); ax.set_yticks([0,16,32,48,63])
fig.colorbar(im,cax=fig.add_axes([.91,.422,.013,.39]),label="Local rate  (× 10⁻³)")
for i in range(2):
    ax=fig.add_axes([.073+.482*i,.12,.394,.213])
    ax.axvspan(-12,0,color="#ecf5fc"); ax.axvspan(0,12,color="#fff3e9")
    axis=np.arange(24)-11.5
    ax.plot(axis,1000*profile(target.sum(0)),color=colors[0],lw=2,label=labels[0])
    for t in range(2):
        v=1000*profile(maps[t,i].sum(1))
        ax.plot(axis,v.mean(0),label=["Original","Additional"][t],lw=1.7,color=colors[i+1],
                ls=["--","-"][t],marker=[None,"o"][t],ms=3.5)
        if t: ax.fill_between(axis,v.min(0),v.max(0),color=colors[i+1],alpha=.13)
    ax.set_title(labels[i+1]+"   /   straight edge",loc="left")
    ax.set_ylabel("Rate  (× 10⁻³)")
    ax.set_xlabel("Distance from boundary   (positive inside)")
    ax.set_xlim(-12,12)
    ax.legend(loc="best",frameon=False,fontsize=9)
fig.text(.064,.019,"Profiles average the central 16 sites along each side. The shaded range spans the three training seeds after further training.",fontsize=10)
save(fig,"interface")
fig=page("Thermal interface   /   scale-ratio correction",
         "Same refined ELU checkpoints, with or without a fixed bond factor. Maps average the eight square symmetries for display.")
def sym(a):
    return np.mean([np.rot90(v,j) for v in (a,a.T) for j in range(4)],axis=0)
mix=[target.sum(0)[None],maps[1,1].sum(1),gains[1].sum(1)]
names2=["Theory","Site scale","Site scale + bond factor"]
for i,(label,a) in enumerate(zip(names2,mix)):
    ax=fig.add_axes([.048+.294*i,.422,.242,.39])
    im=ax.imshow(1000*sym(a.mean(0)),origin="lower",interpolation="nearest",cmap="magma",vmin=15.8,vmax=20.6)
    ax.set_title(label,loc="left")
    ax.set_xticks([0,16,32,48,63]); ax.set_yticks([0,16,32,48,63])
fig.colorbar(im,cax=fig.add_axes([.91,.422,.013,.39]),label="Local rate  (× 10⁻³)")
ax=fig.add_axes([.072,.13,.405,.21])
ax.axvspan(-12,0,color="#ecf5fc"); ax.axvspan(0,12,color="#fff3e9")
axis=np.arange(24)-11.5
for a,label,c in zip(mix,names2,[colors[0],colors[2],"#8d408e"]):
    p=1000*profile(a)
    ax.plot(axis,p.mean(0),lw=1.7,marker="o",ms=3,color=c,label=label)
ax.set_ylabel("Rate  (× 10⁻³)")
ax.set_xlabel("Distance from boundary   (positive inside)")
ax.set_title("Straight edges",loc="left")
ax.set_xlim(-12,12)
ax.legend(loc="upper right",frameon=False,fontsize=8)
ax=fig.add_axes([.558,.13,.4,.21])
vals=[reference[[3,5,0]][None],*[np.stack([metrics(a)[[3,5,0]] for a in dataset]) for dataset in (maps[1,1],gains[1])]]
for j,(a,c) in enumerate(zip(vals,[colors[0],colors[2],"#8d408e"])):
    xx=np.arange(3)+.255*(j-1)
    avg=a.mean(0)
    ax.bar(xx,avg,width=.23,color=c)
    if j: ax.errorbar(xx,avg,a.std(0,ddof=1),fmt="none",color=ink,capsize=3,lw=1)
    for X,Y in zip(xx,avg):
        ax.text(X,Y+3,f"{Y:.1f}",ha="center",va="bottom",color=c,size=9)
ax.set_xticks(np.arange(3),["k=2","k=4","Total"])
ax.set_ylim(0,84)
ax.set_title("Shell contributions and total",loc="left")
ax.set_ylabel("EP rate")
ax.grid(axis="y",alpha=.2)
fig.text(.068,.027,"The bond factor uses training variances only. It is a first-order model correction, not an exact identity. Test pairs are shared across methods.",size=10)
save(fig,"gain")
pdf.close()

