"""Compare learned and Lorentzian AMB force curls on matched states.

All derivatives use physical field units and the sign convention
Omega(x,y) = d F(x)/d phi(y) - d F(y)/d phi(x). Project the directions
onto the subspace of fixed mass in each of the four parity classes.
"""
from pathlib import Path
import argparse
import csv
import hashlib

import numpy as np
import torch

from kneep_response import (N, D, PROJECTS, step_bank, geometry, Physics,
                            LorentzianStepper, ShellForceKNEEP2D)
from kneep_remote_response import gradients, R, OFFSETS

AX = (1, 2)
ORDER = {tuple(v): i for i, v in enumerate(OFFSETS)}
POS = np.array([i for i, (y,x) in enumerate(OFFSETS) if y > 0 or (y == 0 and x > 0)])
REV = np.array([ORDER[tuple(-a)] for a in OFFSETS])
Q = N*N//4


def learn_curl(jac):
    """Return Q0 (J - J.T) Q0 for each x and y=x+a, |a|<=5, a positive.

    Q0 subtracts each parity mean. Project before selecting the entries.
    The unprojected curl is exactly zero outside the model support.
    """
    # rows[..., i,j] = sum of unprojected curl over all columns whose
    # parity differs by (i,j), including all orientations of each pair.
    rows = np.zeros((*jac.shape[:3], 2, 2))
    h = np.empty((len(POS), *jac.shape[:3]))
    for i, k in enumerate(POS):
        a, b = OFFSETS[k]
        v = jac[..., k] - np.roll(jac[..., REV[k]], (-a, -b), axis=AX)
        h[i] = v
        rows[..., a%2, b%2] += v - np.roll(v, (a, b), axis=AX)
    rows /= Q
    for i, k in enumerate(POS):
        a, b = OFFSETS[k]
        z = rows[..., a%2, b%2]
        avg = z.reshape(len(z), N//2, 2, N//2, 2).mean((1, 3))
        h[i] -= z - np.roll(z, (-a, -b), axis=AX)
        h[i] += np.tile(avg, (1, N//2, N//2))
    return h


def reference_curl(mids, K, p):
    """Analytic derivative of F = -P |K phi|^2 / D per unit coefficient."""
    real = np.fft.ifft2(K).real
    left = np.fft.ifft2(p).real
    modes = np.fft.fft2(mids.numpy())
    def jac(a, b):
        weight = left * np.roll(real, (a, b), (-2, -1))
        multiplier = np.sum(np.fft.fft2(weight).conj()*K, axis=0)
        return (-2/D)*np.fft.ifft2(modes*multiplier).real
    # The left and right null modes are already annihilated by P and K.
    assert abs(K[:, ::N//2, ::N//2]).max() < 1.e-10
    assert abs(p[::N//2, ::N//2]).max() == 0
    return np.stack([jac(a,b)-np.roll(jac(-a,-b), (-a,-b), axis=AX)
                     for a,b in OFFSETS[POS]])


def check(curl, force, m):
    """Direct finite difference of an infinitesimal circulation on the lattice."""
    def impulse(x):
        u = torch.zeros_like(m)
        u[x] = 1.
        u[x[0]%2::2, x[1]%2::2] -= 1./Q
        return u
    x = (17, 39)
    u = impulse(x)
    eps = 1.e-5
    def df(v):
        return (force(m+eps*v)-force(m-eps*v))/(2*eps)
    Fu = df(u)
    errors = []
    for a in [(0,1), (2,-1), (3,3), (4,0), (1,5)]:
        y = tuple(np.array(x) + a)
        v = impulse(y)
        exact = curl[np.where(POS == ORDER[a])[0][0], 0, x[0], x[1]]
        approx = float((u*df(v)-v*Fu).sum())
        errors.append(abs(exact-approx))
    print("projected curl finite difference max error", max(errors), flush=True)
    assert max(errors) < 3.e-6


def compare(out, i, group, label, obs, ref):
    """Sufficient statistics for per-shell and pooled scores, no fitted scale."""
    for r0, r1 in [(1,5), (1,2), (3,5)] + [(r,r) for r in range(1,6)]:
        chosen = (R[POS]>=r0) & (R[POS]<=r1)
        j = slice(np.flatnonzero(chosen)[0], np.flatnonzero(chosen)[-1]+1)
        assert chosen[j].all()
        a, b = obs[j], ref[j]
        aa, ab, bb = [np.einsum('rfyx,rfyx->f', x, y, optimize=False)
                      for x, y in ((a,a), (a,b), (b,b))]
        for bank in ('pooled', 'own', 'zero', 'test5'):
            idx = {'pooled':slice(None), 'own':slice(i*3, i*3+3),
                   'zero':slice(0,3), 'test5':slice(15,18)}[bank]
            ua, cross, ub = (v[idx].mean()/(N*N*sum(chosen)) for v in (aa,ab,bb))
            if ub == 0 or ua == 0:
                continue
            out.append([i*.001, group, label, bank, r0, r1,
                        np.sqrt(ua), np.sqrt(ub), cross/np.sqrt(ua*ub), cross/ub,
                        np.sqrt(max(ua+ub-2*cross, 0)/ub)])


def save_csv(path, header, rows):
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def run(args):
    d = args.out
    d.mkdir(exist_ok=True, parents=True)
    _, mids = step_bank(args.root)
    G, B, B5, _, _, p = geometry()
    local, long, cut = [reference_curl(mids, k, p) for k in (G, B, B5)]
    print('computed physical curls', flush=True)
    rows, meta = [], []
    maps = {'offset': OFFSETS[POS], 'field':mids[15].numpy(),
            'local':-local[:,15], 'long':long[:,15], 'cut':cut[:,15]}
    for i in range(8):
        g = i*.001
        path = args.weights / f'case_{i:03d}' / 'best.pt'
        c = torch.load(path, map_location='cpu', weights_only=True)
        net = ShellForceKNEEP2D(**c['model']).eval().double().requires_grad_(False)
        net.load_state_dict(c['model_state'])
        m, sd = float(c['mean']), float(c['std'])
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(d / f'response_{i}.npz') as data:
            assert checksum == str(data['sha256'])
        meta.append([g, c['best_iteration'], m, sd, checksum])
        _, jac = gradients(net, m, sd, mids)
        obs = learn_curl(jac)
        del jac
        ref = -local + g*long
        if i in (0, 5, 7):
            step = LorentzianStepper(Physics(lam=-1., g=g), device='cpu',
                                     lramb_root=str(PROJECTS/'LRAMB'))
            def net_force(z):
                v = ((z-m)/sd)[None,None]
                return sum(br(v)[0,0] for br in net.branches)/(sd*N*N)
            check(ref, lambda z: -step.effective_active(z[None])[0]/D, mids[0])
            check(obs, net_force, mids[0])
        maps[f'obs{i}'] = obs[:,15]
        if i == 0:
            baseline = obs
        compare(rows, i, 'total', 'full', obs, ref)
        compare(rows, i, 'total', 'local', obs, -local)
        compare(rows, i, 'total', 'cut', obs, -local+g*cut)
        if i:
            delta = obs - baseline
            compare(rows, i, 'delta', 'full', delta, g*long)
            compare(rows, i, 'delta', 'cut', delta, g*cut)
        print('g, type, ref, bank, Rlo, Rhi, NN rms, ref rms, cosine, gain, rel error')
        for v in rows:
            if v[0] == g and v[2:6] == ['full','pooled',1,5]:
                print(v[:6], np.round(v[6:], 4), flush=True)
    save_csv(d/'curl.csv', 'g response ref bank Rlo Rhi nn_rms ref_rms cosine gain relative_error', rows)
    save_csv(d/'models.csv','g iteration mean std sha256', meta)
    np.savez_compressed(d / 'curl_maps.npz', **maps)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    root = PROJECTS / 'therm_lam1'
    p.add_argument('--root', type=Path, default=root)
    p.add_argument('--weights', type=Path, default=root / 'weights')
    p.add_argument('--out', type=Path, default=root / 'response_matched')
    run(p.parse_args())
