"""Plot the saved two-temperature SAOU maps; no smoothing or image interpolation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

out=Path("thermal_square")
ink="#162839"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.right":False,
                     "axes.spines.top":False,"text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":ink,"ytick.color":ink,"axes.edgecolor":"#b2c0c7",
                     "axes.titleweight":"bold","pdf.fonttype":42})
def profile(a):
    # Average the four straight sides, using the central 16 sites along each side.
    return np.mean([np.rot90(a,k,axes=(-2,-1))[...,24:40,8:24].mean(axis=-2) for k in range(4)],axis=0)

def draw(k):
    d=np.load(out/f"k{k}.npz")
    fig=plt.figure(figsize=(13,8.6))
    fig.text(.057,.942,["SAOU   /   Temperature boundary","SAOU with springs   /   Heat transport"][k],
             size=21,weight="bold")
    fig.text(.057,.902,"Periodic 64 ? 64 lattice     /     P$_3$ = (0.6, 0, 0.3, 0, 0.3)     /     "+
        [r"$\kappa=0$     /     Rotational coupling only",r"$\kappa=1$     /     Nearest-neighbor springs"][k],size=12)
    x=np.arange(16)-7.5
    maps=[d["T"],d["sample_ep"].mean(0)*1000,d["Q"] if k else d["sample_skew"].mean(0)*1000]
    titles=["A    Bath temperature","B    Local entropy production",["C    Net outward skew transfer","C    Heat released to the baths"][k]]
    units=["Temperature",r"Rate per site ($\times 10^{-3}$)",["Rate per site ($\\times 10^{-3}$)","Rate per site"][k]]
    for i,a in enumerate(maps):
        left=.057+i*.322
        ax=fig.add_axes([left,.447,.255,.3855])
        ax.set_title(titles[i],loc="left",pad=10,size=12)
        if i==0:
            opts=dict(cmap=ListedColormap(["#c2e2f0","#ffb67f"]),vmin=0,vmax=4)
        elif i==1:
            opts=dict(cmap="magma",vmin=8 if k else 16.6,vmax=266 if k else 20.5)
        else:
            opts=dict(cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-.85 if k else -8,vcenter=0,vmax=.46 if k else 12))
        im=ax.imshow(a,origin="lower",interpolation="nearest",**opts)
        ax.set_xticks([0,16,32,48,63]); ax.set_yticks([0,16,32,48,63])
        ax.tick_params(length=2,pad=3,labelsize=9)
        if i==0:
            ax.text(31.5,31.5,"T = 3",ha="center",va="center",weight="bold",size=15)
            ax.text(31.5,56,"T = 1",ha="center",va="center",weight="bold",size=12)
            if k:
                for s in np.arange(19.5,48,6):
                    for edge,sign in [(15.5,-1),(47.5,1)]:
                        for swap in [True,False]:
                            tip=(edge+3.2*sign,s)
                            tail=(edge-2.9*sign,s)
                            ax.annotate("",xy=tip[::-1] if swap else tip,xytext=tail[::-1] if swap else tail,
                                        arrowprops=dict(arrowstyle="-|>",lw=1.2,color=ink,mutation_scale=12))
            ax.text(.5,-.17,["Hot square: 16?47 on both axes","Arrows show boundary current direction"][k],
                    ha="center",transform=ax.transAxes,size=10)
        else:
            cb=fig.colorbar(im,cax=fig.add_axes([left,.392,.255,.015]),orientation="horizontal")
            cb.ax.tick_params(labelsize=9,length=2)
            if i==2:
                cb.set_ticks([-.8,-.4,0,.2,.4] if k else [-8,-4,0,4,8,12])
            cb.set_label(units[i],size=9,labelpad=1)
    for i in [0,1]:
        ax=fig.add_axes([.075+.474*i,.103,.397,.172])
        ax.axvspan(-8,0,color="#ecf6fa")
        ax.axvspan(0,8,color="#fff2e7")
        ax.axvline(0,color="#697d86",linestyle=":",lw=1)
        if i==0:
            a=d["ep"]*1000
            data=d["sample_ep"]*1000
            ax.set_title("D    Entropy production across a straight edge",loc="left",size=11,pad=8)
        else:
            a=d["Q"] if k else d["transfer"]*1000
            data=d["sample_Q"] if k else d["sample_skew"]*1000
            ax.set_title(["E    Skew transfer across a straight edge","E    Bath heat across a straight edge"][k],loc="left",size=11,pad=8)
            ax.axhline(0,color="#a9b3b8",lw=.7)
        val=profile(data)
        ax.plot(x,profile(a),lw=1.6,color="#1e4465",label="Stationary theory")
        ax.errorbar(x,val.mean(0),val.std(0,ddof=1)/np.sqrt(len(val)),color="#bf4526",fmt="o",ms=4,capsize=2,
                     label="Simulation ? SE",zorder=4)
        ax.set_xlim(-8,8); ax.set_xticks(np.arange(-8,9,2))
        ax.set_xlabel("Distance from boundary (sites)"); ax.set_ylabel(units[i+1],size=9)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(labelsize=9,length=3)
    h,l=ax.get_legend_handles_labels()
    fig.legend(h,l,ncol=2,frameon=False,loc="lower center",bbox_to_anchor=(.5,-.002),fontsize=10)
    fig.savefig(out/f"map{k}.png",dpi=180)
    fig.savefig(out/f"small{k}.png",dpi=72)
    return fig

def controls():
    d=np.load(out/"k0.npz")
    unit=float(d["unit"])
    temp=d["T"]
    fig,axes=plt.subplots(2,3,figsize=(12.6,8.8))
    fig.subplots_adjust(left=.095,right=.83,top=.81,bottom=.105,wspace=.13,hspace=.22)
    fig.text(.055,.94,"SAOU   /   Bath heat and the temperature contrast",size=20,weight="bold")
    fig.text(.055,.9,"Original rotational model, no springs.   Positive heat rates indicate energy released into a bath.",size=12)
    for j,(a,b,Q) in enumerate([(1,1,np.full_like(temp,unit)),(3,1,d["Q"]),(1,3,d["Qswap"])]):
        t=np.where(temp==3,a,b)
        excess=Q-unit*t
        mask=temp==3
        print("center / outer",a,b,"Q",Q[mask].sum(),Q[~mask].sum(),"excess",excess[mask].sum(),excess[~mask].sum())
        assert abs(excess.sum())<1.e-7
        axes[0,j].set_title(f"Center {a}   /   Outside {b}",pad=10,fontsize=12)
        for r,values in enumerate((Q,excess)):
            ax=axes[r,j]
            m=ax.imshow(values*1000,origin="lower",cmap="RdBu_r" if r else "inferno",
                        vmin=-12 if r else 0,vmax=12 if r else 52,interpolation="nearest")
            ax.set_xticks([0,16,32,48,63])
            ax.set_yticks([0,16,32,48,63])
            ax.tick_params(labelsize=9,length=2)
            if j==0:
                ax.set_ylabel(["Bath heat rate","Excess over local baseline"][r],size=12,weight="bold")
            if j==2:
                box=ax.get_position()
                cb=fig.colorbar(m,cax=fig.add_axes([.849,box.y0,.014,box.height]))
                cb.set_label(r"Rate per site ($\\times 10^{-3}$)",size=11)
    fig.text(.06,.036,r"Stationary solution.   Local baseline = $0.016875\\,T_i$, the rate of a uniform bath at the same temperature.   Excess is a signed difference.",size=11)
    fig.savefig(out/"bath.png",dpi=180)
    fig.savefig(out/"bath_check.png",dpi=66)
    return fig


with PdfPages(out/"saou_maps.pdf") as pdf:
    for k in (0,1):
        fig=draw(k)
        pdf.savefig(fig)
        plt.close(fig)
    fig=controls()
    pdf.savefig(fig)
    plt.close(fig)

