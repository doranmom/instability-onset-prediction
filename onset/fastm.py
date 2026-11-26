import numpy as np
class Fast:
    """Weighted AP and AUROC for a fixed score vector, matching sklearn (tie-aware)."""
    def __init__(self, y, p):
        o = np.argsort(-p, kind='mergesort'); self.o = o; self.y = y[o].astype(float)
        ps = p[o]; self.last = np.r_[np.where(np.diff(ps) != 0)[0], len(ps) - 1]
    def __call__(self, w):
        w = w[self.o].astype(float); tp = np.cumsum(w * self.y)[self.last]; fp = np.cumsum(w * (1 - self.y))[self.last]
        P, N = tp[-1], fp[-1]
        prec = tp / np.maximum(tp + fp, 1e-300); rec = tp / P
        ap = np.sum(np.diff(np.r_[0, rec]) * prec)
        tpr = np.r_[0, tp / P]; fpr = np.r_[0, fp / N]
        auc = np.trapz(tpr, fpr) if hasattr(np, 'trapz') else np.trapezoid(tpr, fpr)
        return ap, auc
