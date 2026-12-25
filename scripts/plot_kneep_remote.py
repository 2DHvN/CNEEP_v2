"""Plot physical interventions on the frozen g=.005 KNEEP checkpoint."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED = '#152944', '#4d637c'
TEAL, BLUE, COPPER, GREY = '#008578', '#325ab5', '#d45623', '#727e90'
plt.rcParams.update({'text.color': INK, 'axes.edgecolor': '#acbac9',
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.right': False, 'axes.spines.top': False,
                     'font.size': 11, 'axes.labelsize': 12, 'legend.fontsize': 10,
                     'legend.frameon': False, 'pdf.fonttype': 42})


def chart(ax, title, subtitle):
    ax.text(0, 1.145, title, transform=ax.transAxes, fontsize=14, weight='bold')
    ax.text(0, 1.055, subtitle, transform=ax.transAxes, color=MUTED, fontsize=10.7)
    ax.grid(axis='y', color='#dfE6ef', linewidth=.85)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, pad=5)


def setup(title, subtitle, top=.68):
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.6))
    fig.subplots_adjust(left=.08, right=.97, bottom=.21, top=top, wspace=.275)
    fig.text(.052, .91, title, fontsize=19, weight='bold')
    fig.text(.052, .85, subtitle, fontsize=12, color=MUTED)
    return fig, ax


def export(fig, root, name):
    for ext in ('png', 'pdf'):
        fig.savefig(root/f'{name}.{ext}', dpi=155, facecolor='white')
    plt.close(fig)


def report(root):
    f = np.load(root/'remote.npz')
    d = f['d']
    g = np.arange(8)/1000
    y, score, raw, branch = [np.sqrt(f[k].mean(1)) for k in
                             ['force', 'score', 'drift', 'branches']]
    cut = np.sqrt(f['cut'].mean(0))
    use = d >= 15
    amp = np.sqrt(f['magnitude'].mean(1))
    floor = np.sqrt(f['noise'].mean(1))
    scaled = amp/floor[:, None]
    assert (cut[use] == 0).all() and (y[0, use] == 0).all()
    np.testing.assert_allclose(y[5], amp[1])
    print('RMS over fields, directions and locations')
    print('noise SDs', floor)
    print('relative response to center, median random',
          (scaled[1, use]/scaled[0, use]).round(3),
          (scaled[1, use]/np.median(scaled[2:-1, use], axis=0)).round(3))
    print('box / network', (scaled[-1, use]/scaled[1, use]).round(4))
    print('fraction vs d=6', y[5, 9]/y[5, 0])
    print('maximum relative departure from linear scaling at d>=15',
          np.max(np.abs(y[1:, use]/y[5, use]*g[5]/g[1:, None]-1)))
    with open(root/'remote.csv', 'w', newline='') as out:
        w = csv.writer(out)
        w.writerow(['g_transition', 'd', 'force_rms', 'score_rate_rms', 'drift_rms',
                    *[f'branch_{i}_rms' for i in range(6)]])
        for i, j in np.ndindex(y.shape):
            w.writerow([g[i], d[j], y[i, j], score[i, j], raw[i, j], *branch[i, j]])
    with open(root/'controls.csv', 'w', newline='') as out:
        w = csv.writer(out)
        w.writerow(['g_transition', 'd', 'cut_force_rms', 'raw_midpoint_per_noise',
                    'kneep_per_noise', *[f'random_{i}_per_noise' for i in range(13, 18)], 'box_per_noise'])
        for j in range(len(d)):
            w.writerow([g[5], d[j], cut[j], *scaled[:, j]])

    fig, (a, b) = setup("KNEEP responds to distant perturbations after one step",
        r"One frozen model trained at $g=0.005$     /     $R_{\max}=5$     /     $\lambda=-1$     /     $\ell=8$     /     $\Delta t=0.01$")
    chart(a, 'A   Distance dependence', 'Both short-range controls coincide at zero.')
    for i, color in [(7, COPPER), (5, TEAL), (3, BLUE)]:
        a.plot(d[use], 1e8*y[i, use], 'o-', color=color, lw=2.1, ms=4.5,
               label=f'Full    g = {g[i]:.3f}')
    a.plot(d[use], 1e8*y[0, use], '-', color=INK, lw=1.6, label='Local   g = 0')
    a.plot(d[use], 1e8*cut[use], 's', mfc='white', mec=INK, ms=5, label='Cut at 5   g = 0.005')
    a.set(xlabel='Distance to the nearer pole, d  (cells)', xlim=(14.6, 28.4),
          xticks=[15, 17, 19, 21, 23, 25, 28])
    a.legend(loc='upper right', labelspacing=.58, frameon=True, framealpha=.96, edgecolor='none')
    chart(b, 'B   Coupling dependence', 'Only the transition dynamics vary along the x-axis.')
    for j, color, marker in [(9, TEAL, 'o'), (14, BLUE, '^'), (19, COPPER, 's')]:
        b.plot(np.arange(8), 1e8*y[:, j], marker=marker, ms=5, lw=2.1,
               color=color, label=f'd = {d[j]}')
    b.legend(loc='upper left', labelspacing=.6, frameon=True, framealpha=.96, edgecolor='none')
    b.set(xlabel=r'Transition coupling  $g$  ($\times 10^{-3}$)',
          xticks=np.arange(8), xlim=(-.18, 7.18))
    for ax in [a, b]:
        ax.set_ylim(-.16, 3.45)
        ax.set_ylabel(r'Force response RMS  ($\times 10^{-8}$)', labelpad=8)
        ax.axhline(0, lw=.75, color=GREY, zorder=-1)
    fig.text(.052, .076,
             r'Perturb the initial field by $+\epsilon$ at $d$ and $-\epsilon$ at $d+2$.  Measure $\partial F_\theta(\phi_{\rm mid})/\partial\epsilon$ at the center using matched noise.',
             fontsize=11)
    fig.text(.052, .035,
             f"24 matched fields   /   {int(f['points'])} locations per field   /   4 directions   /   Local one-step propagation into the patch ends at d = 14.",
             color=MUTED, fontsize=10.5)
    export(fig, root, 'distance')

    fig, (a, b) = setup('How much of this response requires training?',
        r'Full Lorentzian interaction at $g=0.005$     /     Matched inputs, source locations and noise for all detectors')
    chart(a, 'A   From the patch edge to the tail', 'The local and cut curves end at zero beyond d = 14.')
    a.axvspan(14.5, 28.6, color='#e5f4f0', zorder=-4)
    a.axvline(14.5, color=TEAL, lw=1, ls='--')
    a.text(15.15, 3.5e-4, 'Beyond local reach', color=TEAL, fontsize=10.5)
    a.semilogy(d, y[5], 'o-', lw=2, color=TEAL, label='Full', ms=4)
    a.semilogy(d[~use], y[0, ~use], '--', lw=1.7, color=INK, label='Local')
    a.semilogy(d[~use], cut[~use], 's', ms=4, mec=INK, mfc='white', label='Cut at 5')
    a.legend(loc='lower left', labelspacing=.55)
    a.set(xlabel='Distance, d  (cells)', ylabel='Force response RMS  (log scale)',
          xlim=(5.4, 28.5), xticks=[6, 9, 12, 15, 18, 21, 24, 28], ylim=(8.e-10, 7.e-3))
    chart(b, 'B   Controls without training', 'Divide each response by its own one-step noise SD.')
    test = scaled[:, use]*1e6
    rng = test[2:-1]
    b.set_yscale('log')
    b.set_yticks([.02, .05, .1, .2, .5, 1, 2, 5, 10], ['0.02','0.05','0.1','0.2','0.5','1','2','5','10'])
    b.plot(d[use], test[-1], color=INK, lw=1.9, marker='s', ms=4,
           label='11 × 11 patch mean')
    b.fill_between(d[use], rng.min(0), rng.max(0), color=BLUE, alpha=.14)
    b.plot(d[use], np.median(rng, axis=0), ls='--', color=BLUE, lw=2,
           label='Random nets, median + range')
    b.plot(d[use], test[0], color=COPPER, lw=1.8, marker='^', ms=4, label='Raw midpoint at center')
    b.plot(d[use], test[1], color=TEAL, lw=2, marker='o', ms=4, label='Trained KNEEP')
    b.set(xlabel='Distance, d  (cells)', ylabel=r'RMS / noise SD  ($\times 10^{-6}$)',
          xlim=(14.6, 28.4), xticks=[15, 17, 19, 21, 23, 25, 28], ylim=(.011, 14))
    b.legend(loc='lower left', labelspacing=.27, fontsize=9.3, frameon=True, framealpha=.97, edgecolor='none')
    fig.text(.052, .076,
             'The patch mean suppresses conserved noise and gives the largest normalized response. All detectors receive the same midpoint.',
             fontsize=11)
    fig.text(.052, .035,
             'The shaded range spans five initializations. Noise SD uses two independent innovations at fixed initial fields. Values are per unit perturbation.',
             color=MUTED, fontsize=10.5)
    export(fig, root, 'control')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    report(p.parse_args().directory)
