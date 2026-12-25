"""Summarize paired rates and signed contributions. Run on snu-semi."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

d = Path("../therm_lam1/stencils")
cases = [i for i in (0,1,2,5) if (d/f"case{i}.npz").exists()]
methods = ["factored","anchored","raw"]
rows, totals, windows, checks = [],[],[],[]
parts, stats = {}, {}
for i in cases:
    with np.load(d/f"case{i}.npz") as data:
        names = data["names"]
        g = data["g"].item()
        local, nl, ref = data["local"],data["nl"],data["ref"]
        checks.append([g,data["error"].item(),ref.mean(),nl.mean(),local[:,:,0].mean()])
        for method in methods:
            c = data[method].mean(0)
            v = np.diff(np.concatenate([c,local.mean(0)[:,None,:]],axis=1),axis=1,prepend=0.)
            parts[i,method] = v.mean(0)
            np.testing.assert_allclose(v.sum(1),local.mean(0))
            for j,name in enumerate(names):
                rows.append([g,method,name,*v[:,:,j].mean(0),*v[:,:,j].std(0,ddof=1),v[:,:,j].mean(0).sum()])
        total = local+nl[:,:,None]
        paths = total.mean(0)
        bias = (total-ref[:,:,None]).mean(0)
        stats[i] = [paths.mean(0),paths.std(0,ddof=1),ref.mean(),nl.mean()]
        for j,name in enumerate(names):
            totals.append([g,name,ref.mean(),nl.mean(),local[:,:,j].mean(),paths[:,j].mean(),
                paths[:,j].std(ddof=1),bias[:,j].mean(),100*bias[:,j].mean()/ref.mean(),
                bias[:,j].std(ddof=1),total[:,:,j].std(ddof=1),
                np.sqrt(np.mean((total[:,:,j]-ref)**2)),data["uncorrected"][:,:,j].mean()+nl.mean()])
            for n in [100,1000,10000,100000]:
                z = total[:,:,j].reshape(-1,n,3).mean(1)
                truth = ref.reshape(-1,n,3).mean(1)
                e = z-truth
                windows.append([g,name,n,n*.01,z.size,z.mean(),z.std(ddof=1),truth.std(ddof=1),
                                e.mean(),e.std(ddof=1),np.sqrt(np.mean(e**2)),np.abs(e).mean()])
def table(file,header,values):
    with (d/file).open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(values)
table("shells.csv","g method stencil R1 R2 R3plus sd_R1 sd_R2 sd_R3plus lambda_total",rows)
table("total.csv","g stencil reference nonlocal local total trajectory_sd bias bias_percent paired_bias_sd step_sd step_rmse unprojected_local_plus_fixed_nonlocal",totals)
table("windows.csv","g stencil steps duration windows mean sd reference_sd bias paired_sd paired_rmse paired_mae",windows)
table("checks.csv","g max_replay_error reference nonlocal local",checks)
for i in cases:
    print(i)
    for m in methods:
        print(m,parts[i,m].T.round(4))
    print("total",stats[i][0].round(4),"sd",stats[i][1].round(4))

colors = ["#156e79","#425999","#c15c25"]
def save(fig,name):
    for ext in ("pdf","png"):
        fig.savefig(d/f"{name}.{ext}",dpi=150,bbox_inches="tight")
    plt.close(fig)

def heat(ax,m,columns,title,percent=False):
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list("m",["#a54216","#f5cbae","#fbfbfc","#b0dcdf","#075764"])
    limit = np.max(abs(m))
    ax.imshow(m,cmap=cmap,vmin=-limit,vmax=limit,aspect="auto")
    for (j,r),value in np.ndenumerate(m):
        lab = "0" if abs(value)<1e-7 else (f"{value:+.1f}%" if percent else f"{value:+.3f}")
        ax.text(r,j,lab,ha="center",va="center",fontsize=10,
                color="white" if abs(value)>.71*limit else "#152938")
    ax.set_xticks(range(len(columns)),columns)
    ax.set_yticks(range(len(names)),names)
    ax.tick_params(length=0,pad=6)
    ax.xaxis.tick_top()
    ax.set_title(title,loc="left",fontsize=12,weight="bold",pad=14)
    for spine in ax.spines.values():
        spine.set_visible(False)

fig,axes=plt.subplots(1,3,figsize=(13.5,4.4),gridspec_kw=dict(width_ratios=[3,3,4]))
fig.subplots_adjust(top=.73,bottom=.13,wspace=.32)
fig.suptitle("Local activity in Lorentzian AMB    /    Where does the EPR come from?",fontsize=16,weight="bold",y=1.01)
cols=["R = 1","R = 2","R >= 3"]
heat(axes[0],parts[0,"factored"].T,cols,"Gradient radius  /  g = 0")
heat(axes[1],parts[0,"anchored"].T,cols,"Effective force  /  g = 0")
bias=np.stack([100*(stats[i][0]/stats[i][2]-1) for i in cases],axis=1)
heat(axes[2],bias,[f"{i/1000:.3f}" for i in cases],"Total EPR error by g",percent=True)
fig.text(.5,.01,"Signed rates at left and center. Both include the mobility correction. Errors at right use the original discrete solver as reference.",ha="center",fontsize=10)
save(fig,"contributions")

fig,axes=plt.subplots(2,2,figsize=(11,7.6))
fig.subplots_adjust(top=.84,hspace=.44,wspace=.23,bottom=.13)
fig.suptitle("Total EPR and variability    /    Matched trajectories",fontsize=16,weight="bold",y=.98)
fig.legend(handles=[Line2D([],[],marker="o",ls="",color=colors[0],label="Mean +/- trajectory SD"),Line2D([],[],color="#bd5527",ls="--",label="Original solver")],loc="upper center",bbox_to_anchor=(.5,.94),ncol=2,frameon=False)
for ax,i in zip(axes.flat,cases):
    mean,sd,ref,nl=stats[i]
    ax.errorbar(np.arange(7),mean,sd,fmt="o",capsize=4,color=colors[0])
    ax.axhline(ref,color="#bd5527",ls="--",lw=1.3)
    ax.set_xticks(np.arange(7),names)
    ax.set_title(f"g = {i/1000:.3f}     /     Reference {ref:.3f}",loc="left",fontsize=11)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_ylabel("Total EPR")
    ax.set_ylim(3.2,10)
    ax.grid(axis="y",alpha=.25)
fig.text(.5,.035,"Three test trajectories per condition, 100,000 steps each. Only the local gradient estimator changes.",ha="center")
save(fig,"variability")


# Compare the paired error at progressively longer averaging times.
fig,axes=plt.subplots(1,2,figsize=(10,4.7))
fig.subplots_adjust(top=.77,bottom=.17,wspace=.27)
fig.suptitle("Variability of total EPR estimates at g = 0",weight="bold",fontsize=15)
for name,color in zip(names,["#222735","#169790","#2657a5","#9f4087","#ac7918","#c94a20","#742b22"]):
    a=np.array([v[2:] for v in windows if v[0]==0 and v[1]==name])
    # steps, time, n, mean, sd, ref_sd, bias, paired_sd, paired_rmse, paired_mae
    axes[0].plot(a[:,1],a[:,4],".-",label=name,color=color)
    if name!="ISO":
        axes[1].plot(a[:,1],a[:,8],".-",label=name,color=color)
for ax,title in zip(axes,["SD of window means","Paired RMSE vs. solver"]):
    ax.set(xscale="log",yscale="log",xlabel="Window duration",ylabel="EPR")
    ax.set_title(title,loc="left",fontsize=11)
    ax.grid(alpha=.22)
    ax.spines[["right","top"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.93),ncol=7,frameon=False)
fig.text(.5,.01,"Non-overlapping windows across 3 trajectories. ISO is the solver reference, with zero paired error.",ha="center",fontsize=9)
save(fig,"windows")

