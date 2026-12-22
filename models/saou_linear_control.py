"""Single dense spatial convolution acting on the rotated SAOU midpoint."""
import numpy as np
from scipy.optimize import minimize


class LinearSAOUControl:
    """Each offset has its own coefficient. Input is the sufficient statistic
    sum_x J midpoint(x+d) dot increment(x) / T for every spatial offset d.
    """
    def __init__(self, radius):
        self.size = 2 * radius + 1

    def features(self, currents):
        i = (currents.shape[-1] - self.size) // 2
        return currents[:, i:i+self.size, i:i+self.size].reshape(len(currents), -1).copy()

    def fit(self, currents):
        x = self.features(currents)
        scale = x.std(0)

        def objective(w):
            j = x @ (w / scale)
            e = np.exp(-j)
            return (e - j - 1).mean(), -(x.T @ (1 + e)) / (len(j) * scale)

        result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS",
                          options={"gtol": 1e-8})
        if not np.linalg.norm(result.jac) < 1e-5:
            raise RuntimeError(result.message)
        self.kernel = (result.x / scale).reshape(self.size, self.size)
        return self

    def score(self, currents):
        return self.features(currents) @ self.kernel.ravel()
