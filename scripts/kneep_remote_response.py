"""Causal response to a remote, parity-preserving dipole.

Run on CPU from CNEEP_v2. A detector is frozen across all transition g.
Differentiate the force itself as well as the full one-step site score.
Distances are in lattice cells from the observed center to the nearer pole.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from kneep_response import (N, DT, PROJECTS, PROBE, step_bank, geometry, ring,
                            Physics, LorentzianStepper, ShellForceKNEEP2D)

DIST = np.arange(6, 29)
AXES = np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])
OFFSETS = np.vstack([ring(i) for i in range(6)])
R = np.abs(OFFSETS).max(1)


def gradients(model, m, sd, midpoint):
    """Physical force and local Jacobian at every center, in offset order."""
    values, jac = [], []
    z = ((midpoint[:, None]-m)/sd)
    for r, br in enumerate(model.branches):
        conv = br.rel_proj if r else br.center_proj
        weights = conv.weight[:, 0].reshape(len(conv.weight), -1)
        if r:
            weights = weights[:, conv.mask[0, 0].bool().flatten()]
        y = conv(z).detach().requires_grad_(True)
        a = br.force_head(F.elu(y))
        v, = torch.autograd.grad(a.sum(), y)
        values.append(a[:, 0].detach().numpy()/(sd*N*N))
        jac.append((v.permute(0, 2, 3, 1) @ weights).numpy()/(sd**2*N*N))
    return np.sum(values, axis=0), np.concatenate(jac, -1)


def source_tangents(x, pos):
    """Exact full and truncated Euler tangents, all fields and both axes."""
    G, B, B5, qi, q8, _ = geometry()
    stiffness = np.fft.fftfreq(N)*2*np.pi
    a = np.cos(stiffness)
    s = 6 - 4*a[:, None] - 4*a[None] + 2*a[:, None]*a[None]
    z = np.fft.fft2(x)
    def grad(zk, kernel):
        return np.fft.ifft2(zk[..., None, :, :]*kernel).real
    def apply(h, q):
        return np.fft.ifft2(np.fft.fft2(h)*q).real
    def cross(u, v):
        return apply((u*v).sum(axis=-3), -2*qi)
    lhs = [grad(z, k)[:, None] for k in (G, B, B5)]
    tangent = []
    for e in AXES:
        v = np.zeros((len(pos), N, N))
        v[np.arange(len(pos)), pos[:, 0], pos[:, 1]] = 1
        jj = (pos + 2*e) % N
        v[np.arange(len(pos)), jj[:, 0], jj[:, 1]] = -1
        w = np.fft.fft2(v)
        local, full, cut = [cross(u, grad(w, k)) for u, k in zip(lhs, (G, B, B5))]
        passive = apply((-.25+.75*x[:, None]**2)*v + apply(v, s), -q8)
        # x is the initial condition, lambda = -1
        blocks = [passive - local, full, cut]
        centers = (pos[:, None] - DIST[None, :, None]*e) % N
        loc = (centers[:, :, None] + OFFSETS) % N
        sub = np.zeros((3, len(x), len(pos), len(DIST), len(R)))
        for i, h in enumerate(blocks):
            sub[i] = h[:, np.arange(len(pos))[:, None, None], loc[..., 0], loc[..., 1]]
        tangent.append(sub)
    t = np.stack(tangent, axis=2)  # component, field, direction, point, d, offset
    assert abs(t[0, ..., DIST >= 15, :]).max() < 1.e-11
    assert abs(t[2, ..., DIST >= 13, :]).max() < 1.e-11
    # Remove only the known exact zeros at distances outside stencil support.
    t[0, ..., DIST >= 15, :] = 0.
    t[2, ..., DIST >= 13, :] = 0.
    return t


def check_fd(x, normal, pos, step, model, mean, sd, df, dj, raw):
    """Independent central differences of actual stepper and network."""
    eps = 1.e-4
    v = torch.zeros_like(x)
    i, j = pos[0]
    v[:, i, j], v[:, i, (j+2) % N] = 1, -1
    def probe(a):
        b = step(a, normal)
        z = ((b + a)*.5 - mean)/sd
        f = sum(branch(z[:, None])[:, 0] for branch in model.branches)/(sd*N*N)
        return torch.stack([f, f*(b-a)/DT, (b-a)/DT]).detach().numpy()
    diff = (probe(x+eps*v) - probe(x-eps*v))/(2*eps)
    fd = diff[:, :, i, (j-DIST) % N]
    exact = np.stack((df, dj, raw))[:, :len(x), 0, 0]
    print("max finite-difference errors", abs(fd-exact).max((1, 2)))
    np.testing.assert_allclose(fd, exact, atol=5e-9, rtol=3e-5)
    if step.g == 0:
        assert np.max(abs(fd[:, :, DIST >= 15])) == 0


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    fields, _ = step_bank(args.root)
    c = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = ShellForceKNEEP2D(**c["model"]).double().eval().requires_grad_(False)
    model.load_state_dict(c["model_state"])
    assert model.max_distance == 5
    mean, sd = float(c["mean"]), float(c["std"])
    # All 8 paired test-start groups, same 4 axes, points and noise for all g.
    norm = torch.randn(fields.shape[0], 2, N, N, dtype=fields.dtype,
                       generator=torch.Generator().manual_seed(3763))
    selected = np.random.default_rng(577).choice(N*N, args.points, replace=False)
    pos = np.stack(np.unravel_index(selected, (N, N)), axis=-1)
    centers = (pos[None, :, None] - DIST[None, :, None]*AXES[:, None, None]) % N
    print("points, fields", len(pos), len(fields), flush=True)
    t0, tl, tc = source_tangents(fields.numpy(), pos)
    output = {}
    for i in range(8):
        g = i/1000
        step = LorentzianStepper(Physics(lam=-1., g=g), device="cpu",
                                 lramb_root=str(PROJECTS/"LRAMB"))
        y = step(fields, norm)
        f, jac = gradients(model, mean, sd, (fields+y)*.5)
        select = (slice(None), centers[..., 0], centers[..., 1])
        J = jac[select]
        tangent = t0 + g*tl
        # The initial patch is unchanged for d>=6. Only y changes.
        br = np.add.reduceat(J*tangent*(DT/2), [0, 1, 9, 25, 49, 81], axis=-1)
        df = br.sum(-1)
        raw = tangent[..., 0]
        dj = f[select]*raw + df*((y-fields).numpy()[select]/DT)
        if i in (0, 5, 7):
            check_fd(fields[:3], norm[:3], pos, step, model, mean, sd, df, dj, raw)
        metrics = dict(force=df, score=dj, drift=raw, branches=br)
        for key, data in metrics.items():
            output.setdefault(key, []).append((data**2).mean(axis=(1, 2)))
        print(f"{g:.3f} force RMS at d=15,20,25",
              np.sqrt(np.mean(df**2, (0, 1, 2)))[[9, 14, 19]], flush=True)
    # Additional control with short mediator, same detector, matched noise.
    step = LorentzianStepper(Physics(lam=-1., g=PROBE), device="cpu",
                             lramb_root=str(PROJECTS/"LRAMB"))
    B5 = geometry()[2]
    m = (np.fft.ifft2(np.fft.fft2(fields.numpy())[:, None]*B5).real**2).sum(1)
    cut_y = step.base(fields, norm) + DT * step.correlate(
        torch.from_numpy(PROBE*m), step.base.active_kernel)
    _, jac = gradients(model, mean, sd, (fields+cut_y)*.5)
    df = (jac[select]*(t0+PROBE*tc)).sum(-1)*DT/2
    assert np.max(abs(df[..., DIST >= 15])) == 0
    # Raw midpoint and random networks are sensitive without training. To
    # compare their units, use the change caused by resampling the innovation.
    step = LorentzianStepper(Physics(lam=-1., g=PROBE), device="cpu",
                             lramb_root=str(PROJECTS/"LRAMB"))
    norm2 = torch.randn(norm.shape, dtype=norm.dtype,
                        generator=torch.Generator().manual_seed(5254))
    y, y2 = step(fields, norm), step(fields, norm2)
    mid, mid2 = (fields+y)*.5, (fields+y2)*.5
    noise = [((mid.numpy()-mid2.numpy())**2).mean((1, 2))*.5]
    tangent = t0 + PROBE*tl
    magnitude = [((tangent[..., 0]*(DT/2))**2).mean((1, 2))]
    trained = model
    for seed in [None, 13, 14, 15, 16, 17]:
        if seed is not None:
            torch.manual_seed(seed)
            model = ShellForceKNEEP2D(**c["model"]).double().eval().requires_grad_(False)
        f, jac = gradients(model, mean, sd, mid)
        f2 = sum(b((mid2[:, None]-mean)/sd)[:, 0] for b in model.branches)
        f2 = f2.numpy()/(sd*N*N)
        delta = (jac[select]*tangent).sum(-1)*(DT/2)
        noise.append(((f2-f)**2).mean((1, 2))*.5)
        magnitude.append((delta**2).mean((1, 2)))
    # A box average has the same spatial support but requires no training.
    # The spatial average suppresses conserved noise at long wavelengths.
    delta_box = tangent.mean(-1)*(DT/2)
    diff = (mid-mid2)[:, None]
    smoothed = F.avg_pool2d(F.pad(diff, (5, 5, 5, 5), mode="circular"), 11, stride=1)
    noise.append(.5*np.square(smoothed.numpy()[:, 0]).mean((1, 2)))
    magnitude.append((delta_box**2).mean((1, 2)))
    np.testing.assert_allclose(magnitude[1], output["force"][5], atol=1e-29, rtol=1e-11)
    ratios = np.sqrt(np.mean(magnitude, axis=1)/np.mean(noise, axis=1)[:, None])
    print("sensitivity / noise at d=15,20,25 for center, trained, random and box",
          ratios[:, [9, 14, 19]])
    # Compare the actual cut step against the derivative with no FFT truncation
    # of the response, at d=15 and above.
    i, j = pos[0]
    def cut_force(initial):
        mu = np.fft.ifft2(np.fft.fft2(initial.numpy())[:, None]*B5).real
        extra = torch.from_numpy(PROBE*(mu**2).sum(1))
        y = step.base(initial, norm) + DT*step.correlate(extra, step.base.active_kernel)
        v = ((initial+y)[:, None]*.5-mean)/sd
        return sum(b(v)[:, 0] for b in trained.branches)/(N**2*sd)
    perturb = torch.zeros_like(fields)
    perturb[:, i, j], perturb[:, i, (j+2) % N] = 1., -1.
    dcut = (cut_force(fields+perturb*.01)-cut_force(fields-perturb*.01))/.02
    print("independent cut check at d >= 15", float(dcut[:, i, (j-DIST[9:]) % N].abs().max()))
    assert dcut[:, i, (j-DIST[9:]) % N].abs().max().item() < 1e-10
    np.savez_compressed(args.out / "remote.npz", d=DIST, points=args.points,
                        cut=(df**2).mean(axis=(1, 2)), noise=noise, magnitude=magnitude,
                        **output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECTS / "therm_lam1")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--points", type=int, default=32)
    run(parser.parse_args())
