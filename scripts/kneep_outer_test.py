"""R=3..5 on fixed test fields: response strength, direction, and specificity.

Run after kneep_force_curl.py. No repeated fits or independent fields are
inferred from grid sites. Use --singles for an optional same-seed run check.
"""
import argparse
import csv
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from kneep_force_curl import (PROJECTS, POS, R, ShellForceKNEEP2D, gradients,
                              learn_curl, reference_curl, step_bank, geometry, save_csv)

SHELLS = {'3': (3,3), '4': (4,4), '5': (5,5), '3-5': (3,5), '1-2': (1,2)}
BASE = PROJECTS / 'therm_lam1'
DEST = BASE / 'response_matched'


def prod(x,y):
    """Mean over offsets and positions, preserving all individual fields."""
    return np.einsum('rfyx,rfyx->f',x,y)/(len(x)*x.shape[-2]*x.shape[-1])


def curl(path,mids):
    c = torch.load(path, map_location='cpu', weights_only=True)
    model = ShellForceKNEEP2D(**c['model']).eval().double().requires_grad_(False)
    model.load_state_dict(c['model_state'])
    _, jac = gradients(model, float(c['mean']), float(c['std']), mids)
    return learn_curl(jac)


def collect(singles):
    _, mids = step_bank(BASE)
    G,B,B5,_,_,p = geometry()
    local, cut, full = [reference_curl(mids,k,p) for k in (G,B5,B)]
    # Define the full template and remove the best linear combination of
    # the ISO and truncated templates separately in each tested range.
    sets = {}
    for tag,(lo,hi) in SHELLS.items():
        ids = np.flatnonzero((R[POS]>=lo)&(R[POS]<=hi))
        sl = slice(ids.min(),ids.max()+1)
        assert len(ids)==sl.stop-sl.start
        x,y,h = local[sl],cut[sl],full[sl]
        gram = np.array([[prod(a,b).mean() for b in (x,y,h)] for a in (x,y,h)])
        c = np.linalg.solve(gram[:2,:2],gram[:2,2])
        unique = h - c[0]*x - c[1]*y
        for v in (x,y):
            assert abs(prod(unique,v).mean()) < 1.e-9
        sets[tag] = (sl,h,unique)
    with (DEST/'models.csv').open() as f:
        checks = list(csv.DictReader(f))
    with (DEST/'curl.csv').open() as f:
        old = {(float(t['g']), int(t['Rlo']),int(t['Rhi'])):float(t['nn_rms'])
               for t in csv.DictReader(f) if t['ref']=='full' and t['bank']=='pooled'
               and t['response']=='total'}
    cases=[('original',i,BASE/'weights'/f'case_{i:03d}'/'best.pt') for i in range(8)]
    if singles:
        cases += [('same_seed',i,PROJECTS/'KNEEP/results'/f'g{i:04d}'/'case_000/best.pt')
                  for i in range(3,6)]
    results, details = [], []
    for source, i, path in cases:
        print('checking',source,i,flush=True)
        if source=='original':
            assert hashlib.sha256(path.read_bytes()).hexdigest()==checks[i]['sha256']
        obs = curl(path,mids)
        if i == 0:
            baseline = obs
        for tag,(sl,h,u) in sets.items():
            z, b = obs[sl], baseline[sl]
            delta = z-b
            zz,bb,dd,hh,uu,dh,du = [prod(a,v) for a,v in
                [(z,z),(b,b),(delta,delta),(h,h),(u,u),(delta,h),(delta,u)]]
            rms = np.sqrt(zz.mean())
            if source=='original':
                np.testing.assert_allclose(rms,old[(i*.001,*SHELLS[tag])],rtol=1e-9)
            def angle(p,q):
                return p.mean()/np.sqrt(dd.mean()*q.mean()) if i else np.nan
            row=[source,i*.001,tag,rms,np.sqrt(zz.mean()/bb.mean()),np.sqrt(dd.mean()),
                 int((zz>bb).sum()),angle(dh,hh),dh.mean()/hh.mean(),int((dh>0).sum()),
                 uu.mean()/hh.mean(),angle(du,uu),du.mean()/uu.mean(),int((du>0).sum())]
            results.append(row)
            if tag in ('4','3-5'):
                print(tag,np.round(row[3:],6))
            for j in range(len(mids)):
                details.append([source,i*.001,tag,(j//3)*.001,j%3,np.sqrt(zz[j]),
                                np.sqrt(bb[j]),np.sqrt(dd[j]),dh[j]/hh[j],du[j]/uu[j]])
    save_csv(DEST/'outer_by_field.csv',
             'source g radii input_g test_member rms rms_zero delta_rms aligned_g residual_g',details)
    save_csv(DEST/'outer.csv','source g radii rms rms_ratio delta_rms n_rms_higher cosine '
             'aligned_g n_aligned_positive residual_power residual_cosine residual_g n_residual_positive',
             results)


def plot():
    with (DEST/'outer.csv').open() as f:
        all_rows = list(csv.DictReader(f))
    def values(tag,key,source='original'):
        return np.array([float(t[key]) for t in all_rows
                         if t['source']==source and t['radii']==tag])
    ink, soft, teal, blue, rust = '#142b44','#4d647a','#007d71','#3a61ae','#c6562b'
    plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.edgecolor':'#a6b7c8',
                         'axes.labelcolor':ink,'axes.spines.top':False,'axes.spines.right':False,
                         'xtick.color':soft,'ytick.color':soft,'text.color':ink,'pdf.fonttype':42})
    fig,(a,b,c)=plt.subplots(1,3,figsize=(14,5.65))
    fig.subplots_adjust(left=.065,right=.975,bottom=.23,top=.66,wspace=.31)
    fig.text(.04,.90,'How does the response outside R = 2 change with g?',weight='bold',fontsize=19)
    fig.text(.04,.826,'KNEEP on 24 identical test fields across all models     /     Lorentzian AMB     /     $R_{\\max}=5$,   $\\ell=8$,   $\\lambda=-1$',color=soft,fontsize=12)
    g = np.arange(8)
    for ax,title in zip([a,b,c],['A   Strength vs. g = 0','B   Change along the physics','C   Beyond short-range terms']):
        ax.set_title(title,loc='left',fontsize=13,weight='bold',pad=15)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e2e8ef')
        ax.tick_params(length=0,pad=5)
        ax.set(xticks=g,xlim=(-.15,7.18),xlabel=r'Training $g$  ($\times 10^{-3}$)')
    for ax in [b,c]:
        ax.axhline(0,color=soft,lw=.9)
        ax.plot(g,g,ls='--',color=soft,lw=1.35,label='Exact physics')
        ax.set_ylim(-1.65,7.65)
        ax.set_ylabel(r'Projected $g$  ($\times 10^{-3}$)')
    a.axhline(1,color=soft,lw=.9,ls='--')
    for tag,color,m in [('3',blue,'o'), ('4',teal,'s'), ('5',rust,'^')]:
        opts=dict(color=color,marker=m,ms=5,lw=2.1,label='R = '+tag)
        a.plot(g,values(tag,'rms_ratio'),**opts)
        b.plot(g,1000*values(tag,'aligned_g'),**opts)
    a.set(ylabel='RMS / baseline RMS',ylim=(.78,1.96))
    a.legend(loc='upper left',frameon=False,fontsize=10.5)
    c.plot(g,1000*values('3-5','aligned_g'),color=blue,lw=2,marker='o',ms=5,label='Full template')
    c.plot(g,1000*values('3-5','residual_g'),color=rust,lw=2,marker='s',ms=5,label='Residual template')
    c.legend(loc='upper left',frameon=False,fontsize=10)
    fig.text(.04,.079,'B and C use the change from g = 0. The dashed diagonal is exact recovery. C pools R = 3–5 and removes the ISO and radius-5 cut templates.',fontsize=10.5)
    fig.text(.04,.035,'One original fit per coupling. Each point uses the same midpoint inputs. The residual test is specific to these two controls.',color=soft,fontsize=10.5)
    for ext in ('png','pdf'):
        fig.savefig(DEST/('outer.'+ext),dpi=150)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--singles',action='store_true')
    parser.add_argument('--plot-only',action='store_true')
    args=parser.parse_args()
    if not args.plot_only:
        collect(args.singles)
    plot()
