"""Run paired SAOU stress cases with shared random draws and independent test sets."""
import numpy as np
import saou_linear_seeds as s


def run(name, b, a):
    theta = np.r_[b, a]
    s.mu = 2 * s.rho * np.sin(s.dt * (s.K @ theta))
    s.test = s.mu @ s.K / s.dt
    truth = 2 * (s.K @ theta) @ s.K
    targets = np.array([np.linalg.solve(B, theta) * (truth @ B)
                        for B in (np.eye(5), s.relative)])
    rows = []
    for seed in range(20):
        data = s.sample(seed)
        absolute, _ = s.fit(data, np.eye(5))
        rel, regrouped = s.fit(data, s.relative)
        assert np.max(abs(absolute - regrouped)) < 1e-4
        test = s.sample(1000 + seed, batches=2).mean(0) / s.dt
        w = np.linalg.solve(s.relative, absolute / s.test)
        rows.append([absolute, rel, w * (test @ s.relative)])
    print(name)
    for label, y, target in zip(('abs', 'rel', 'rel_test1024'), np.array(rows).transpose(1, 0, 2),
                                targets[[0, 1, 1]]):
        err = y[:, 1:] - target[1:]
        single = np.sqrt(np.mean(err**2))
        ensemble = np.sqrt(np.mean(err.mean(0)**2))
        print(label, 'RMSE', round(single, 3), round(ensemble, 3),
              'total', round(y.sum(1).mean(), 2), round(target.sum(), 2))
        if label != 'abs':
            print(target, y.mean(0), y.std(0, ddof=1))


if __name__ == '__main__':
    np.set_printoptions(precision=2, suppress=True)
    run('base', .2, s.a)
    run('zero center', 0., s.a)
    run('null shell 1', .0625, s.a)
    run('alternating', .2, s.a * [1, -1, 1, -1])
    run('strong center', .5, s.a)

