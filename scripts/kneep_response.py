"""Measure frozen shell-force responses on a common midpoint bank, CPU only.

Run from CNEEP_v2 with KNEEP and LRAMB as siblings. The data root holds
run.json, 000.pt ... 007.pt and weights/case_000/best.pt ... case_007/best.pt.
Only reduced statistics are written. No fitting or parameter updates.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

PROJECTS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECTS / key) for key in ("KNEEP", "LRAMB")]
from models.lorentzian import LorentzianStepper, Physics
from shell_force import ShellForceKNEEP2D
from lramb.stencils import symbols, DX

N, D, ELL, DT = 64, .01, 8., .01
PROBE = .005


def geometry():
    s, q8, qi, p, _ = symbols(N)
    gx = np.zeros_like(s)
    gx[:3, :3] = DX
    gx = np.roll(gx, (-1, -1), axis=(0, 1))
    G = np.fft.fft2(np.stack([gx, gx.T])).conj()
    B = G / (s + ELL**-2)
    a = abs(np.fft.fftfreq(N) * N)
    B5 = np.fft.fft2(np.fft.ifft2(B).real * (np.maximum.outer(a, a) <= 5))
    return G, B, B5, qi, q8, p


def step_bank(root):
    """One midpoint on each of the three test starts per coupling."""
    cfg = json.loads((root / "run.json").read_text())
    assert [cfg["settings"][k] for k in ("train_members", "validation_members",
                                         "test_members")] == [100, 25, 3]
    fields, mids = [], []
    rng = torch.Generator().manual_seed(72381)
    for i in range(8):
        p = Physics(**cfg["conditions"][i])
        assert p == Physics(lam=-1., g=.001*i, ell=ELL)
        step = LorentzianStepper(p, device="cpu", lramb_root=str(PROJECTS / "LRAMB"))
        x = torch.load(root / f"{i:03d}.pt", weights_only=True, map_location="cpu")[125:]
        z = torch.randn((3, 2, N, N), dtype=x.dtype, generator=rng)
        y = step(x, z)
        fields.append(x)
        mids.append((x+y)/2)
    return torch.cat(fields), torch.cat(mids)


def ring(r):
    a = np.arange(-r, r+1)
    y, x = np.meshgrid(a, a, indexing="ij")
    return np.stack((y, x), -1)[np.maximum(abs(y), abs(x)) == r]


def mean_hessian(branch, x, sd, *, check=False):
    """Average Hessian by frame. Combine one J^T diag(w) J per ELU.

    The branch acts on normalized x. Its output multiplies a normalized
    increment and is spatially averaged. The conversion is 1/(sd^3*N^2).
    """
    conv = branch.rel_proj
    assert isinstance(branch.activation, nn.ELU) and branch.activation.alpha == 1
    assert all(isinstance(m, nn.Conv2d) or (isinstance(m, nn.ELU) and m.alpha == 1)
               for m in branch.force_head)
    layers = [m for m in branch.force_head if isinstance(m, nn.Conv2d)]
    assert len(layers) == 3 and all(m.kernel_size == (1, 1) for m in layers)
    w1 = conv.weight[:, 0, conv.mask[0, 0].bool()]
    w2, w3, w4 = [m.weight[:, :, 0, 0] for m in layers]
    r = branch.radius
    coords = ring(r)
    assert len(coords) == w1.shape[1]
    y = torch.cat([conv(batch).permute(0, 2, 3, 1).contiguous()
                   for batch in x.split(4)]).flatten(1, 2)
    result = []
    for frame in y:
        A = frame
        B = nn.functional.elu(A) @ w2.T + layers[0].bias
        C = nn.functional.elu(B) @ w3.T + layers[1].bias
        d1, d2, d3 = [torch.exp(t.clamp_max(0)) for t in (A, B, C)]
        b3 = w4 * d3
        b2 = (b3 @ w3) * d2
        b1 = (b2 @ w2) * d1
        H = w1.T @ ((b1 * (A < 0)).sum(0)[:, None] * w1)
        for first in range(0, N*N, 512):
            sl = slice(first, first + 512)
            J = w2 @ (d1[sl, :, None] * w1)
            for q, t, jac in [(b2[sl], B[sl], J),
                              (b3[sl], C[sl], w3 @ (d2[sl, :, None] * J))]:
                j = jac.flatten(0, 1)
                H += j.T @ ((q * (t < 0)).reshape(-1, 1) * j)
        result.append(H / (N**4 * sd**3))
    result = torch.stack(result)
    if check:
        # Test against the original masked convolution and PyTorch autograd.
        u = torch.tensor(coords)
        rows, cols = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
        patches = x[0, 0, (rows[:, :, None] + u[:, 0]) % N,
                    (cols[:, :, None] + u[:, 1]) % N].reshape(N*N, -1)
        torch.testing.assert_close(patches @ w1.T + conv.bias, y[0])
        with torch.enable_grad():
            v = patches.detach().requires_grad_()
            out = nn.functional.elu(v @ w1.T + conv.bias)[:, :, None, None]
            out = branch.force_head(out)
            torch.testing.assert_close(out.flatten(), branch(x[:1]).flatten())
            grad, = torch.autograd.grad(out.sum(), v, create_graph=True)
            for vec in (torch.ones(len(u)), torch.sin(.47*u[:, 1].double())):
                hv, = torch.autograd.grad((grad * vec).sum(), v, retain_graph=True)
                torch.testing.assert_close(hv.mean(0)/(sd**3*N**2),
                                           result[0] @ vec.double(), atol=1e-10, rtol=1e-8)
    return result.numpy()


def response(model, x, mean, sd):
    """Score sensitivity to a common g=.005 one-step intervention.

    Same field and same noise across conditions. Prepoint response also
    computed by direct contraction with the change in deterministic drift.
    """
    G, B, B5, qi, q8, _ = geometry()
    step = LorentzianStepper(Physics(lam=-1., g=PROBE, ell=ELL), device="cpu",
                             lramb_root=str(PROJECTS / "LRAMB"))
    z = np.fft.fft2(x.numpy())
    def drift(kernel):
        m = (np.fft.ifft2(z[:, None] * kernel).real**2).sum(1)
        return np.fft.ifft2(-qi * np.fft.fft2(m)).real
    near, full, loc = (drift(k) for k in (B5, B, G))
    tail = torch.from_numpy(PROBE*(full-near))
    inp = (x[:, None] - mean)/sd
    F = torch.cat([torch.cat([b(v) for b in model.branches], 1)
                   for v in inp.split(4)]) / (sd * N*N)
    forcing = np.stack([PROBE*(full-near), PROBE*near, loc], 1)
    pre = np.einsum("bryx,bkyx->brk", F.numpy(), forcing)
    noise = np.fft.ifft2(np.fft.fft2(F.numpy()) * q8).real
    gram = np.einsum("bryx,bsyx->brs", F.numpy(), noise)
    def value(y):
        return torch.cat([model(v) for v in ((torch.stack([x, y], 1)[:, :, None]
                                              - mean)/sd).split(4)])
    rng = torch.Generator().manual_seed(8019)
    paired = []
    for _ in range(2):
        eta = torch.randn(len(x), 2, N, N, dtype=x.dtype, generator=rng)
        y = step(x, eta)
        yc = y - DT * tail
        torch.testing.assert_close(y - step.base(x, eta), DT*PROBE*torch.from_numpy(full))
        paired.append(((value(y)-value(yc))/DT).numpy())
    return pre, gram, np.mean(paired, axis=0)

def physical_hessians(r):
    """Local, full and cut terms of -P mu/D per unit coefficient."""
    G, B, B5, _, _, p = geometry()
    yy, xx = np.indices((N, N))
    a, b = ring(r).T[:, :, None, None]
    P = np.fft.ifft2(p).real
    def hessian(K):
        kernel = np.fft.ifft2(K).real
        u = kernel[:, (yy-a) % N, (xx-b) % N]
        return -2/D * np.einsum('cixy,cjxy,xy->ij', u, u, P, optimize=True)
    ans = np.stack([hessian(k) for k in (G, B, B5)])
    diff = np.abs(ring(r)[:, None] - ring(r)[None]).max(-1)
    np.testing.assert_allclose(ans[0][diff > 2], 0, atol=1e-12)
    return ans


def run(args):
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)
    x, mids = step_bank(args.root)
    for idx in args.cases:
        path = args.weights / f"case_{idx:03d}" / "best.pt"
        if args.single_runs:
            path = PROJECTS / "KNEEP" / "results" / f"g{idx:04d}" / "case_000/best.pt"
        c = torch.load(path, map_location="cpu", weights_only=True)
        model = ShellForceKNEEP2D(**c["model"]).eval()
        model.load_state_dict(c["model_state"])
        model = model.double()
        assert model.max_distance == 5 and model.activation_name == "elu"
        m, sd = float(c["mean"]), float(c["std"])
        print("case", idx, "iter", c["best_iteration"], "sd", sd, flush=True)
        ans = dict(idx=idx, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   iteration=int(c["best_iteration"]), mean=m, std=sd)
        ans["pre"], ans["gram"], ans["chi"] = response(model, x, m, sd)
        print("paired", ans["chi"].mean(0).round(5), flush=True)
        for r in range(1, 6):
            ans[f"ref{r}"] = physical_hessians(r)
            ans[f"xy{r}"] = ring(r)
            ans[f"H{r}"] = mean_hessian(model.branches[r], (mids[:, None]-m)/sd,
                                        sd, check=(idx == args.cases[0]))
            print("shell", r, "mean rms", np.mean(ans[f"H{r}"]**2)**.5, flush=True)
        np.savez_compressed(dest / f"response_{idx}.npz", **ans)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = PROJECTS / "therm_lam1"
    parser.add_argument("--root", type=Path, default=base)
    parser.add_argument("--weights", type=Path, default=base / "weights")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--single-runs", action="store_true",
                        help="Use the separate pilot checkpoints for cases 3, 4, 5")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    run(args)
