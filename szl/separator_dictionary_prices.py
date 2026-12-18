"""Dictionary columns left out of the restricted master, priced against
each new separator y.  Dictionaries reach tens of thousands of columns, so
one vectorised float pass ranks them and only the shortlist gets an exact
price; a column enters only with an exactly negative price."""
import numpy as np

from .separator_root_proposals import price


def _qnorm(q):
    """Exact squared coefficient norm of the root (normalises the price)."""
    return sum(c * c for c in q.values()) if q else 1


class Leftovers:
    def __init__(self, cols):
        self.cols = cols
        self.alive = np.ones(len(cols), dtype=bool)
        self.index, rows, idx, vals = {}, [], [], []
        for k, c in enumerate(cols):
            for m, v in c.poly.items():
                rows.append(self.index.setdefault(m, len(self.index)))
                idx.append(k)
                vals.append(float(v))
        self.rows = np.array(rows, dtype=int)
        self.idx = np.array(idx, dtype=int)
        self.vals = np.array(vals, dtype=float)
        self.norm = np.array([sum(float(v) ** 2 for v in c.q.values())
                              if c.q else 1.0 for c in cols], dtype=float)

    def take_negative(self, y, limit):
        """Up to `limit` live columns of exactly negative price, most
        negative normalised price first; they leave the leftover set."""
        if not self.cols:
            return []
        top = max(abs(v) for v in y.values())
        yv = np.zeros(len(self.index))
        for m, v in y.items():
            if m in self.index:
                yv[self.index[m]] = float(v / top)
        rough = np.bincount(self.idx, weights=self.vals * yv[self.rows],
                            minlength=len(self.cols)) / self.norm
        rough[~self.alive] = np.inf
        short = [k for k in np.argsort(rough)[:4 * limit]
                 if rough[k] < 1e-9]                    # rounding slack
        exact = sorted((price(self.cols[k].poly, y) / _qnorm(self.cols[k].q),
                        int(k)) for k in short)
        chosen = [k for p, k in exact if p < 0][:limit]
        self.alive[chosen] = False
        return [self.cols[k] for k in chosen]

    def all_nonnegative(self, y):
        """Exact check over every live column (used only to claim that no
        dictionary column can enter)."""
        return all(price(c.poly, y) >= 0
                   for c, live in zip(self.cols, self.alive) if live)
