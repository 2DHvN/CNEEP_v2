"""Paired linear ShellForce NEEP fits on independent stationary SAOU transitions."""
import numpy as np
from scipy.optimize import minimize

L, dt = 32, 0.01
a = 0.5 / np.sqrt(np.arange(1, 5))
b = 0.2
x = np.abs(np.fft.fftfreq(L) * L)
r = np.maximum.outer(x, x)
K = np.stack([np.fft.fft2((r == k) / (r == k).sum()).real.ravel()
              for k in range(5)], axis=1)
theta = np.r_[b, a]
phase = dt * (K @ theta)
rho = np.exp(-dt)
# Complex unitary Fourier modes have independent real and imaginary N(0,1).
# Midpoint rotational current equals Im(conj(X) Y) for a transition X -> Y.
mu = 2 * rho * np.sin(phase)
test = mu @ K / dt
relative = np.eye(5)
relative[0, 1:] = -1


def sample(seed, batches=32):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(batches):
        power = rng.exponential(2, (512, L * L))
        current = power * (mu / 2) + np.sqrt(power * (1 - rho**2)) * rng.standard_normal(power.shape)
        out.append(current @ K)
    return np.vstack(out)


def fit(data, basis):
    features = data @ basis

    def loss(w):
        j = features @ w
        e = np.exp(-j)
        return (e - j - 1).mean(), -features.T @ (1 + e) / len(j)

    result = minimize(loss, np.zeros(features.shape[1]), jac=True, method="BFGS",
                      options={"gtol": 1e-8})
    assert np.linalg.norm(result.jac) < 1e-5
    w = result.x
    return w * (test @ basis), (basis @ w) * test


if __name__ == "__main__":
    truth = 2 * (K @ theta) @ K
    print("targets", theta * truth, np.linalg.solve(relative, theta) * (truth @ relative))
    rows = []
    for seed in range(20):
        data = sample(seed)
        absolute, _ = fit(data, np.eye(5))
        rel, regrouped = fit(data, relative)
        only, only_regrouped = fit(data, relative[:, 1:])
        rows.append([absolute, rel, regrouped, np.r_[0, only], only_regrouped])
    rows = np.array(rows)
    np.set_printoptions(precision=4)
    for name, values in zip(["absolute", "relative", "regrouped", "no local", "no local regrouped"],
                            rows.transpose(1, 0, 2)):
        v = np.column_stack([values, values[:, 1:].sum(1), values.sum(1)])
        print(name, v.mean(0), v.std(0, ddof=1))
    print("max paired difference", abs(rows[:, 0] - rows[:, 2]).max())

