"""Summarize completed scaled P3 KNEEP seeds. Units are rates, not increments."""
from pathlib import Path
import sys
import csv
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize,TwoSlopeNorm
from matplotlib.patches import Patch

sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
from shell_force import ShellForceKNEEP2D
root=Path("scaled_square")
out=root/"results"
out.mkdir(exist_ok=True)
seeds=[s for s in (5,6,7,8) if (root/f"s{s}_fresh.npz").exists()]
assert len(seeds)>=2
runs=("base","fresh")
gt=np.load(root/f"s{seeds[0]}_base.npz")
T=gt["T"]
exact=gt["finite"]
cont=gt["continuous"]
N=T.size
x,y=np.meshgrid(np.arange(64)-31.5,np.arange(64)-31.5)
d=np.maximum(abs(x),abs(y))-16
flat=np.minimum(abs(x),abs(y))<8
masks={"cold_bulk":d>=8,"hot_bulk":d<=-8,"cold_edge":(d==.5)&flat,
       "hot_edge":(d==-.5)&flat,"corner":(abs(x)==15.5)&(abs(y)==15.5),"all":d<100}
def measure(field):
    a=field.sum(0)
    v=dict(total=a.sum(),**{f"k{i}":b.sum() for i,b in enumerate(field[:5])})
    for k,mask in masks.items():
        v[k]=a[mask].mean()
    v["hot_to_cold"]=v["hot_bulk"]/v["cold_bulk"]
    v["cold_rise"]=v["cold_edge"]-v["cold_bulk"]
    v["hot_drop"]=v["hot_bulk"]-v["hot_edge"]
    v["corner_drop"]=v["hot_bulk"]-v["corner"]
    v["map_r"]=np.corrcoef(exact.sum(0).ravel(),a.ravel())[0,1]
    v["map_rel_l2"]=np.linalg.norm(a-exact.sum(0))/np.linalg.norm(exact.sum(0))
    return v

def profile(a):
    return np.mean([np.rot90(a,k,axes=(-2,-1))[...,24:40,:].mean(-2) for k in range(4)],axis=0)
ref=measure(exact)
def line(field):
    v=measure(field)
    return [*v.values(),*[100*v[k]/ref[k] for k in keep]]
keep=["total","k2","k4","cold_bulk","hot_bulk","cold_edge","hot_edge","corner","cold_rise","hot_drop","corner_drop"]
header=["stage","seed","estimator",*ref.keys(),*[k+"_pct" for k in keep]]
rows=[["theory","","finite",*line(exact)],["theory","","continuous",*line(cont)]]
maps={}
history={}
logs=[]
@torch.no_grad()
def forces(ck):
    # Direct test on held-out stationary fields, independent of all fitting and EP test data.
    net=ShellForceKNEEP2D(**ck["params"]).cuda().eval()
    net.load_state_dict(ck["model"])
    g=torch.Generator(device="cuda").manual_seed(41141)
    t=torch.tensor(T,device="cuda")
    coord=torch.arange(-4,5,device="cuda").abs()
    radius=torch.maximum(coord[:,None],coord)
    filt=torch.stack([(radius==k).float()/(8*k) for k in (2,4)])[:,None]
    stat=torch.zeros(4,64,64,dtype=torch.double,device="cuda")
    mean,std=ck["mean"].cuda(),ck["std"].cuda()
    for _ in range(32):
        z=torch.randn(128,2,64,64,generator=g,device="cuda")*t.sqrt()
        avg=F.conv2d(F.pad(z.reshape(-1,1,64,64),(4,)*4,mode="circular"),filt).view(128,2,2,64,64)
        w=.3*avg.sum(2)
        real=torch.stack([-w[:,1],w[:,0]],1)
        inp=(torch.stack([z,z],1)-mean)/std
        pred=net(inp,return_forces=True).sum(1)/(N*std[:,0])
        for i,v in enumerate((real*real,real*pred,pred*pred,(pred-real)**2)):
            stat[i]+=v.sum((0,1),dtype=torch.double)
    return stat.cpu().numpy()
for stage in runs:
    values={name:[] for name in ["raw","paired","conditional"]}
    for seed in seeds:
        key=f"s{seed}_{stage}"
        ck=torch.load(root/(key+".pt"),map_location="cpu",weights_only=True)
        history[stage,seed]=ck
        assert ck["best"]==ck["history"][np.argmin(ck["val"])]
        logs.extend([[stage,seed,i,l,i==ck["best"]] for i,l in zip(ck["history"],ck["val"])])
        with np.load(root/(key+".npz")) as z:
            assert np.allclose(z["finite"],exact)
            for name in values:
                a=z[name]
                rows.append([stage,seed,name,*line(a)])
                values[name].append(a)
        cache=out/(key+"_force.npy")
        if not cache.exists():
            np.save(cache,forces(ck))
    for name,items in values.items():
        maps[stage,name]=np.stack(items)
        m=np.mean(items,axis=0)
        lines=np.array([line(a) for a in items])
        rows.extend([[stage,"mean",name,*lines.mean(0)],[stage,"sd",name,*lines.std(0,ddof=1)],
                     [stage,"ensemble_map",name,*line(m)]])
        print(stage,name,"total",lines[:,0].round(3),"r,relative L2",np.round(line(m)[-len(keep)-2:-len(keep)],5))
with (out/"scores.csv").open("w",newline="") as f:
    writer=csv.writer(f); writer.writerow(header); writer.writerows(rows)
with (out/"validation.csv").open("w",newline="") as f:
    w=csv.writer(f); w.writerow(["stage","seed","step","loss","selected"]); w.writerows(logs)
with (out/"force.csv").open("w",newline="") as f:
    w=csv.writer(f); w.writerow(["stage","seed","region","projection","cosine","relative_L2"])
    for stage in runs:
        for seed in seeds:
            a=np.load(out/f"s{seed}_{stage}_force.npy")
            for region,mask in masks.items():
                g,b,p,e=a[:,mask].sum(1)
                w.writerow([stage,seed,region,b/g,b/np.sqrt(g*p),np.sqrt(e/g)])
np.savez_compressed(out/"maps.npz",finite=exact,continuous=cont,T=T,seeds=seeds,
    **{stage+"_"+name:v for (stage,name),v in maps.items()})

ink="#182e43"
colors=[ink,"#ce7034","#008273"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.spines.right":False,
    "axes.spines.top":False,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,
    "ytick.color":ink,"axes.edgecolor":"#b6c5ce","axes.titleweight":"bold",
    "axes.titlepad":9,"pdf.fonttype":42,"axes.axisbelow":True})
pdf=PdfPages(out/"scaled_saou.pdf")
def page(title,note):
    fig=plt.figure(figsize=(13.2,8.35))
    fig.text(.06,.935,title,weight="bold",fontsize=21)
    fig.text(.06,.89,note,fontsize=11)
    return fig
def save(fig,key):
    pdf.savefig(fig)
    fig.savefig(out/f"{key}.png",dpi=170)
    fig.savefig(out/f"{key}_check.png",dpi=73)
    plt.close(fig)
def triptych(fig,ims,titles,bounds):
    for i,(a,title) in enumerate(zip(ims,titles)):
        ax=fig.add_axes([.057+.29*i,.438,.247,.39])
        im=ax.imshow(a,origin="lower",interpolation="nearest",cmap="magma",norm=Normalize(*bounds))
        ax.set_title(title,loc="left")
        ax.set_xticks([0,16,32,48,63]); ax.set_yticks([0,16,32,48,63])
        ax.tick_params(length=2,labelsize=9)
    fig.colorbar(im,cax=fig.add_axes([.897,.438,.012,.39]),label="EP rate per site")
pred=maps["fresh","paired"].sum(1)
base=maps["base","paired"].sum(1)
true=exact.sum(0)
raw=maps["fresh","raw"].sum(1)
cond=maps["fresh","conditional"].sum(1)
axis=np.arange(64)-15.5
fig=page("Temperature-scaled SAOU   /   local entropy production",
         f"Absolute ELU KNEEP   /   global scaling only   /   {len(seeds)} training seeds   /   no springs   /   T = 3 inside, T = 1 outside")
triptych(fig,[true,pred.mean(0),raw.mean(0)],["Theory at Δt = 0.002","KNEEP   /   paired noise","KNEEP   /   ordinary noise"],(0,.175))
for j in range(2):
    ax=fig.add_axes([.074+.48*j,.122,.399,.222])
    ax.axvspan(-12,0,color="#ecf5fc"); ax.axvspan(0,12,color="#fff3e9")
    for i,(data,label) in enumerate(zip([true[None],base,pred],["Theory","Initial","Refined"])):
        v=profile(data)
        ax.plot(axis[:16] if j else axis,(v.mean(0)[:16] if j else v.mean(0)),color=colors[i],label=label,ls="--" if i==1 else "-",lw=2 if not i else 1.4,
                marker="o" if i==2 else None,ms=3)
        if i==2: ax.fill_between(axis,v.min(0),v.max(0),where=(axis<0 if j else None),color=colors[2],lw=0,alpha=.16)
    ax.set_xlim((-10,10) if j==0 else (-9,-.1))
    ax.set_ylim((0,.167) if j==0 else (.013,.035))
    ax.set_title(["Across the thermal interface","Cold side   /   expanded view"][j],loc="left")
    ax.legend(frameon=False,fontsize=9,loc="center left" if j==0 else "upper left")
    ax.set_xlabel("Distance from boundary (sites, positive inside)")
    ax.set_ylabel("EP rate per site")
fig.text(.062,.024,"Profiles average the central 16 sites on each side. Shading spans the refined training seeds. Maps use a common scale with clipping for display.",size=9.5)
save(fig,"maps")
fig=page("Shell spectrum and training checks",
         "Error bars show sample SD across training seeds. Theory uses the exact finite-time Gaussian transition law.")
for j in range(2):
    ax=fig.add_axes([.068+.478*j,.516,.409,.279])
    if j==0:
        sel=["k0","k1","k2","k3","k4"]
        ticks=["0","1","2","3","4"]
    else:
        sel=["k2","k4","total"]
        ticks=["k=2","k=4","Total"]
    for i,data in enumerate([[exact],maps["base","paired"],maps["fresh","paired"]]):
        a=np.asarray([[measure(v)[k] for k in sel] for v in data])
        if j: a=100*a/np.asarray([ref[k] for k in sel])
        xx=np.arange(len(sel))+(i-1)*.262
        ax.bar(xx,a.mean(0),width=.24,color=colors[i])
        if i: ax.errorbar(xx,a.mean(0),a.std(0,ddof=1),fmt="none",lw=1,capsize=3,color=ink)
        for q,z in zip(xx,a.mean(0)):
            if z>1: ax.text(q,z+(5 if j else 7)+(0 if j or i!=1 else 11),f"{z:.1f}",ha="center",color=colors[i],weight="bold",fontsize=8)
    ax.set_xticks(range(len(ticks)),ticks)
    ax.set_title(["Shell contribution","Recovery relative to theory"][j],loc="left")
    if not j: ax.set_xlabel("Shell k")
    ax.set_ylabel(["EP rate","Recovery (%)"][j])
    ax.set_ylim((-1,166) if not j else (0,123))
    ax.grid(axis="y",alpha=.25)
fig.legend(handles=[Patch(color=c,label=s) for c,s in zip(colors,["Theory","Initial","Refined"])],
           loc="upper right",bbox_to_anchor=(.965,.972),ncol=3,frameon=False)
for j,stage in enumerate(runs):
    ax=fig.add_axes([.07+.48*j,.113,.407,.26])
    for i,s in enumerate(seeds):
        ck=history[stage,s]
        xx,yy=ck["history"],ck["val"]
        color=["#243959","#b95329","#007e76","#81419b"][i]
        ax.plot(xx,yy,color=color,lw=1.3,label=f"Seed {s}")
        ax.scatter([ck["best"]],[min(yy)],color=color,s=24,zorder=3)
    ax.set_title(["Initial training   /   fixed pairs","Refinement   /   fresh pairs"][j],loc="left")
    if j==0:
        ax.legend(ncol=2,frameon=False,fontsize=9)
    ax.grid(alpha=.22)
    ax.set_ylabel("Validation loss"); ax.set_xlabel("Optimizer updates")
fig.text(.06,.022,"Points mark the selected checkpoints. Refinement starts at the lowest validation loss of each initial run.",fontsize=10)
save(fig,"spectra")
def remove_bulk(a):
    return a-np.where(d>0,a[masks["cold_bulk"]].mean(),a[masks["hot_bulk"]].mean())
def symmetric(a):
    return np.mean([np.rot90(z,i) for z in (a,a.T) for i in range(4)],axis=0)
fig=page("Local deviations from the two bulk rates",
         "Each map subtracts its own cold and hot bulk means, measured at least eight sites from the boundary.")
residuals=[remove_bulk(true),remove_bulk(pred.mean(0))]
for i,(a,title) in enumerate(zip([*residuals,symmetric(residuals[1])],
        ["Theory","KNEEP   /   paired noise","KNEEP   /   symmetrized"])):
    ax=fig.add_axes([.057+.29*i,.438,.247,.39])
    im=ax.imshow(1000*a,origin="lower",interpolation="nearest",cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-75,vcenter=0,vmax=19))
    ax.set_title(title,loc="left")
    ax.set_xticks([0,16,32,48,63]); ax.set_yticks([0,16,32,48,63])
    ax.tick_params(length=2,labelsize=9)
fig.colorbar(im,cax=fig.add_axes([.897,.438,.012,.39]),label="Change in EP rate  (× 10⁻³)",ticks=[-75,-50,-25,0,10,19])
for j in range(2):
    ax=fig.add_axes([.074+.48*j,.122,.399,.222])
    sel=(axis<0)&(axis>-9) if j==0 else (axis>0)&(axis<9)
    for i,data in enumerate([true[None],pred]):
        v=1000*profile(np.stack([remove_bulk(a) for a in data]))[:,sel]
        color=colors[2*i]
        ax.plot(axis[sel],v.mean(0),label=["Theory","KNEEP"][i],color=color,marker=["o","s"][i])
        if i: ax.fill_between(axis[sel],v.min(0),v.max(0),color=color,alpha=.2,lw=0)
    ax.set_xlabel("Distance from boundary (sites, positive inside)")
    ax.set_ylabel("Change in rate  (× 10⁻³)")
    ax.set_title(["Cold side   /   increase","Hot side   /   decrease"][j],loc="left")
    ax.legend(frameon=False)
fig.text(.06,.024,"Changes are relative to the local bulk. Negative values do not indicate negative EP. The right map averages rotations and reflections.",size=9.5)
save(fig,"edges")
pdf.close()

