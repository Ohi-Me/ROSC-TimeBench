import numpy as np
def qpu(q1, q0, tail=1.0, lo=0.0, G=801):
    def qf(q):
        a, b, c = q; iqr = c - a
        return np.interp(np.linspace(0, 1, G), [0, .25, .5, .75, 1], [max(lo, a - tail * iqr), a, b, c, c + tail * iqr])
    x1 = np.sort(qf(q1)); x0 = qf(q0)
    lt = np.searchsorted(x1, x0, "left"); le = np.searchsorted(x1, x0, "right")
    return (lt.sum() + 0.5 * (le - lt).sum()) / (G * G)
