"""Original KNEEP fits versus the AMB response. Run kneep_response.py and
kneep_force_curl.py first. No scalar rescaling is fitted to the plotted data.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.pyplot as plt
import numpy as np

from kneep_force_curl import save_csv, reference_curl
from kneep_response import geometry, N, D, PROJECTS, step_bank

GVAL = np.arange(8)*.001
INK, SOFT, TEAL, GOLD, BLUE = '#142e42', '#506379', '#007e79', '#bc521d', '#3962a7'
HEAT = LinearSegmentedColormap.from_list('signed',
    ['#9a391b', '#dc7c46', '#f6c8a3', '#f9f9f7', '#95d5cc', '#299a97', '#055453'])
WAVE = LinearSegmentedColormap.from_list('amplitude',
    ['#154888', '#6da1d7', '#f9faf9', '#ed9977', '#a42e1b'])
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.edgecolor':'#b1becc', 'axes.spines.top':False, 'axes.spines.right':False,
    'xtick.color':SOFT, 'ytick.color':SOFT, 'legend.frameon':False, 'pdf.fonttype':42})


def scores(x, y):
    """Cosine, fitted gain onto reference, relative L2 error."""
    a, b, c = (t.ravel()@u.ravel() for t, u in ((x,x), (x,y), (y,y)))
    return [b/np.sqrt(a*c), b/c, np.sqrt(max(a+c-2*b, 0)/c)]


def harmonic(d):
    # u=cos(2kx+2a), v=cos(kx+a). Phase average analytically, x and y axes.
    m = np.arange(1, 16)
    k = m*2*np.pi/N
    data = []
    for i in range(8):
        with np.load(d/f'response_{i}.npz') as f:
            data.append({key:f[key] for key in f.files})
    obs = 0.
    pairs, angles = [], []
    for r in range(1, 6):
        a = data[0][f'xy{r}']
        h = np.array([x[f'H{r}'] for x in data])
        q = a.T[:, None, :]*k[None, :, None]
        t = (np.cos(q[..., None]+q[..., None, :]) -
             np.cos(2*q[..., None]-q[..., None, :]))/4
        obs += np.einsum('gfij,kmij->gfkm', h, t, optimize=True)
        # Raw Hessian diagnostics in the active force convention, before
        # antisymmetry. A stationary potential can enter this comparison.
        unit = a/np.linalg.norm(a, axis=1, keepdims=True)
        theta = np.arccos(np.clip(unit@unit.T, -1, 1))*180/np.pi
        sep = np.abs(a[:, None]-a[None]).max(-1)
        H = h.mean(1)
        p = data[0][f'ref{r}']
        for i, g in enumerate(GVAL):
            for typ, net, ref in [('total', H[i], -p[0]+g*p[1]),
                                   ('delta', H[i]-H[0], g*p[1])]:
                if typ == 'delta' and not i:
                    continue
                for minimum in (1, 3, 6):
                    sel = np.triu(sep >= minimum)
                    if sel.any():
                        pairs.append([g, typ, r, minimum, sel.sum(), *scores(net[sel],ref[sel])])
                for j in range(6):
                    sel = np.triu((sep >= 1) & (np.minimum(5, ((theta+1.e-7)//30)) == j))
                    if sel.any():
                        angles.append([g, typ, r, 30*j, 30*(j+1), sel.sum(),
                                       ref[sel].mean(), net[sel].mean()])
    save_csv(d/'pairs.csv','g response R min_pair_distance count cosine gain relative_error',pairs)
    save_csv(d/'angles.csv','g response R degrees_min degrees_max count physics kneep', angles)
    G, B, B5, _, _, p = geometry()
    def physical(K):
        s = K[0,0].imag
        return (p[0,2*m]*s[m]**2 + p[0,m]*s[m]*s[2*m])/(2*D)
    full, cut = [-physical(G)[None]+GVAL[:, None]*physical(t) for t in (B,B5)]
    # Verify the physical normalization using real cosine perturbations.
    for j in (0, 1, 4, 10):
        x = k[j]*np.arange(N)
        u, v = [np.tile(np.cos(l*x),(N,1)) for l in (2,1)]
        def apply(a,K):
            return np.fft.ifft2(np.fft.fft2(a)*K).real
        for K in (G,B,B5):
            U, V = apply(u,K), apply(v,K)
            t = -2/D*(apply(u,p)*(V**2).sum(0)-apply(v,p)*(U*V).sum(0)).mean()
            np.testing.assert_allclose(t, physical(K)[j], atol=1.e-9)
    x = obs.mean(axis=(1,2))
    lines, summary = [], []
    for i, g in enumerate(GVAL):
        for j in range(len(m)):
            lines.append([g, m[j], N/m[j], full[i,j], cut[i,j], x[i,j],
                          *obs[i,:,:,j].mean(0), obs[i,3*i:3*i+3,:,j].mean(),
                          full[i,j]-full[0,j], cut[i,j]-cut[0,j], x[i,j]-x[0,j]])
        if i:
            summary.append([g,*scores(x[i],full[i]),*scores(x[i]-x[0],full[i]-full[0])])
    save_csv(d/'waves.csv','g m wavelength physics cut kneep kneep_y kneep_x kneep_own delta_ref delta_cut delta_nn',lines)
    save_csv(d/'wave_scores.csv','g cosine gain relative_error delta_cosine delta_gain delta_relative_error',summary)
    print('m=1,2 physics, NN, own states')
    print(np.c_[full[:,:2], x[:,:2], [obs[i,3*i:3*i+3,:,:2].mean((0,1)) for i in range(8)]].round(3))
    return m, full, cut, x


def read_curl(d):
    with (d/'curl.csv').open() as f:
        rows = list(csv.DictReader(f))
    def get(i, a=1, b=5, group='delta', label='full', bank='pooled'):
        q = [t for t in rows if float(t['g'])==GVAL[i] and t['response']==group
             and t['bank']==bank and int(t['Rlo'])==a and int(t['Rhi'])==b and t['ref']==label]
        assert len(q) == 1
        return {k:float(q[0][k]) for k in ('nn_rms','ref_rms','cosine','gain','relative_error')}
    return get


def partial(d, get):
    # Independent check for the portion of the full response not parallel
    # to the cut template or a change in local activity. No fit to NN outputs.
    _, mids = step_bank(PROJECTS / 'therm_lam1')
    G, B, B5, _, _, p = geometry()
    tmpl = np.stack([reference_curl(mids,k,p).ravel() for k in (G,B5,B)])
    tmpl[0] *= -1
    norms = np.linalg.norm(tmpl,axis=1)
    tmpl /= norms[:,None]
    corr = tmpl@tmpl.T
    rows = []
    for start in (1,0):
        coeff = np.linalg.solve(corr[start:2,start:2],corr[start:2,2])
        power = 1-corr[start:2,2]@coeff
        def inner(t):
            return t['cosine']*t['nn_rms']
        for i in range(1,8):
            local = inner(get(i,group='total',label='local'))-inner(get(0,group='total',label='local'))
            v = np.array([local, inner(get(i,label='cut')),inner(get(i))])
            proj = v[2]-coeff@v[start:2]
            rows.append([GVAL[i], 'cut' if start else 'cut+lambda', corr[1,2],
                         power, proj/get(i)['nn_rms']/np.sqrt(power),
                         proj/(get(i)['ref_rms']*power)])
    save_csv(d/'residual.csv','g removed full_cut_cosine residual_energy_fraction cosine gain',rows)
    print('net vs distinct component',rows[4],rows[-3])


def export(fig,d,name):
    for fmt in ('png','pdf'):
        fig.savefig(d/f'{name}.{fmt}', dpi=155, facecolor='white')
    plt.close(fig)


def gallery(d, get):
    with np.load(d/'curl_maps.npz') as f:
        a = f['offset']
        full, nn = f['local']+.005*f['long'], f['obs5']
        refdiff, delta = .005*f['long'], nn-f['obs0']
    def directional(r, v):
        # Horizontal first moment over the complete shell. The negative
        # offsets follow from Omega(x,x-a)=-Omega(x-a,x).
        w = a[:,1]*(abs(a).max(1)==r)
        return sum(b*(u+np.roll(u,tuple(j),axis=(0,1))) for b,u,j in
                   zip(w,v,a) if b)/(2*abs(w).sum())
    fig = plt.figure(figsize=(13.4, 8.45))
    fig.text(.045,.944,'Which parts of the physical response does KNEEP learn?',
             fontsize=19, weight='bold')
    fig.text(.045,.896,
        r'Lorentzian AMB     /     $\lambda=-1$     /     $\ell=8$     /     $R_{\max}=5$     /     8 original fits on the same 24 fields',
        fontsize=12, color=SOFT)
    fig.text(.045,.823,'A    Spatial response at g = 0.005',fontsize=14,weight='bold')
    for pos, name in zip((.233,.385),('Physics','KNEEP')):
        fig.text(pos,.777,name,weight='bold',ha='center')
    example = []
    specs = [(1, full, nn, 'Total', 7.), (4,refdiff,delta,'Change',.17),
             (5,refdiff,delta,'Change',.12)]
    for k, (r,true,pred,title,limit) in enumerate(specs):
        y = .554-k*.231
        fig.text(.045,y+.128,title,weight='bold',fontsize=11.5)
        fig.text(.045,y+.086,f'R = {r}',color=SOFT,fontsize=12)
        for left, name, z in [(.165,'physics',true),(.317,'kneep',pred)]:
            ax = fig.add_axes([left,y,.136,.214])
            val = directional(r,z)
            example.append(val)
            im = ax.imshow(val,cmap=WAVE,vmin=-limit,vmax=limit,interpolation='nearest')
            ax.set_axis_off()
        bar = fig.colorbar(im,cax=fig.add_axes([.462,y+.016,.008,.18]),ticks=[-limit,0,limit])
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0,labelsize=9)
    np.savez_compressed(d/'examples.npz', **dict(zip(['ref1','nn1','delta_ref4','delta_nn4',
                                                      'delta_ref5','delta_nn5'], example)))
    ax = fig.add_axes([.595,.56,.363,.2])
    fig.text(.558,.823,'B    Agreement across R = 1–5',fontsize=14,weight='bold')
    fig.text(.558,.783,'Cosine similarity using all positions and offsets',color=SOFT, fontsize=10.5)
    for typ,label,c,lo,marker in [('total','Total response',BLUE,0,'o'),
                                  ('delta','Change from g = 0',TEAL,1,'s')]:
        vals = np.array([get(i,group=typ)['cosine'] for i in range(lo,8)])
        ax.plot(np.arange(lo,8),vals,marker=marker,ms=5,c=c,lw=2)
        ax.text(.11 if lo==0 else 1.15,.73 if lo==0 else .41,label,color=c,weight='bold',fontsize=10.5)
    ax.set(xlim=(-.15,7.2),ylim=(0,1.07),xticks=range(8), yticks=[0,.25,.5,.75,1.])
    ax.set_xlabel(r'Training coupling  $g$  ($\times10^{-3}$)',fontsize=10.5)
    ax.grid(axis='y',color='#e4eaef')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,labelsize=10,pad=5)
    fig.text(.558,.418,'C    Where does the change agree?',fontsize=14,weight='bold')
    fig.text(.558,.378,r'Same cosine similarity for $\Omega_g-\Omega_0$, by radius',color=SOFT,fontsize=10.5)
    mat = np.array([[get(i,r,r)['cosine'] for i in range(1,8)] for r in range(1,6)])
    ax = fig.add_axes([.595,.135,.363,.22])
    ax.imshow(mat,vmin=-1,vmax=1,cmap=HEAT,aspect='auto')
    for r,j in np.ndindex(mat.shape):
        v = mat[r,j]
        ax.text(j,r,f'{v:.2f}',ha='center',va='center',fontsize=10.2,
                color='white' if abs(v)>.57 else INK)
    ax.set(xticks=range(7),xticklabels=range(1,8),yticks=range(5),
           yticklabels=[f'R = {r}' for r in range(1,6)])
    ax.tick_params(length=0,labelsize=10,pad=5)
    ax.set_xlabel(r'Training coupling  $g$  ($\times10^{-3}$)',fontsize=10.5)
    ax.spines[:].set_visible(False)
    fig.text(.045,.032,
             'Maps show the horizontal shell moment for one test field. Each row shares a signed scale. Positive cosine indicates agreement in direction.',
             fontsize=10.2,color=SOFT)
    export(fig,d,'response')


def waves(d, data):
    m, full, cut, kn = data
    fig, ax = plt.subplots(1, 3, figsize=(14.2,5.65))
    fig.subplots_adjust(left=.058,right=.976,top=.66,bottom=.23,wspace=.255)
    fig.text(.043,.907, 'Does KNEEP recover the long-wavelength response?',weight='bold',fontsize=19)
    fig.text(.043,.838,
             r'Coupling between modes $m$ and $2m$ in the force curl     /     wavelength $64/m$ cells     /     mean of the two lattice axes',
             fontsize=11.5,color=SOFT)
    for j, (a,title) in enumerate(zip(ax,['A    Local AMB, g = 0','B    Change at g = 0.005',
                                          'C    Longest wavelength, m = 1'])):
        a.set_title(title,loc='left',fontsize=12.5,weight='bold',pad=13)
        a.axhline(0,c='#9faebb',lw=1,zorder=1)
        a.grid(axis='y',color='#e4eaef',lw=.8)
        a.set_axisbelow(True)
        a.tick_params(length=0,pad=4,labelsize=10)
        for arr,label,color,marker,ls in [(full,'Physics',INK,'o','-'),
                                          (cut,'Cut at 5',GOLD,'^','--'),(kn,'KNEEP',TEAL,'s','-')]:
            if j == 0 and label == 'Cut at 5':
                continue
            y = [arr[0],arr[5]-arr[0],arr[:,0]][j]
            a.plot(m if j<2 else range(8),y,ls=ls,marker=marker,ms=4.6,color=color,lw=2,label=label)
        if j<2:
            a.set(xticks=[1,3,5,7,9,11,13,15],xlabel='Input mode m')
        else:
            a.set(xticks=range(8),xlabel=r'Training coupling  $g$  ($\times10^{-3}$)')
        a.set_ylabel([r'$T_m$',r'$T_m(g)-T_m(0)$',r'$T_1$'][j],labelpad=2)
    ax[2].legend(loc='upper left', fontsize=10.5, labelspacing=.4)
    fig.text(.043,.064,
             'Cut at 5 is a physical prediction with the outer mediator sources removed. Each KNEEP point uses the original learned force without amplitude fitting.',
             color=SOFT, fontsize=10.5)
    export(fig,d,'waves')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=PROJECTS/'therm_lam1/response_matched')
    p.add_argument('--plot-only',action='store_true')
    args = p.parse_args()
    inputs = read_curl(args.out)
    gallery(args.out,inputs)
    waves(args.out,harmonic(args.out))
    if not args.plot_only:
        partial(args.out,inputs)
