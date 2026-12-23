"""Generic count-based next-item scorers (toy illustration on synthetic data).

All scorers are fitted by counting on training prefixes and give a score to
every item for the next position. They differ only in how they read history.

* popularity: ignores the history.
* pairwise: adds up item-to-item evidence from each of the last few history
  items separately (one transition table per lag) with a recency decay.
  With one lag it is a plain last-item transition table.
* joint pair context: looks up what followed the exact ordered pair of the
  last two items, backed off to the last-item table when the pair is rare.
  It is the only scorer here that can use a joint effect of two items.

These are deliberately simple stand-ins for "pairwise evidence" and "joint
evidence". They are not models from any paper.
"""
import math


class CountScorers:
    """Counts transitions once, then exposes several scorers."""

    def __init__(self, n_items, max_lag=3, smooth=1.0, backoff=3.0):
        self.n = n_items
        self.max_lag = max_lag
        self.smooth = smooth      # pseudo-counts toward popularity in lag tables
        self.backoff = backoff    # pseudo-counts toward the last-item table for pairs

    def fit(self, seqs):
        """Count popularity, per-lag transitions and ordered-pair transitions."""
        n = self.n
        counts = [0] * n
        for s in seqs:
            for x in s:
                counts[x] += 1
        total = sum(counts)
        self.pop = [(c + 1.0) / (total + n) for c in counts]

        self.lag = []
        for k in range(1, self.max_lag + 1):
            table = [[0] * n for _ in range(n)]
            for s in seqs:
                for t in range(k, len(s)):
                    table[s[t - k]][s[t]] += 1
            probs = []
            for row in table:
                tot = sum(row)
                probs.append([(row[j] + self.smooth * self.pop[j]) / (tot + self.smooth)
                              for j in range(n)])
            self.lag.append(probs)

        joint = [[0] * n for _ in range(n * n)]
        for s in seqs:
            for t in range(2, len(s)):
                joint[s[t - 2] * n + s[t - 1]][s[t]] += 1
        self.joint = joint
        self.joint_tot = [sum(r) for r in joint]
        return self

    def score_popularity(self, hist):
        """Same scores for every history."""
        return list(self.pop)

    def score_pairwise(self, hist, n_lags, decay):
        """Sum of per-lag transition probabilities, weight decay**(lag-1)."""
        out = [0.0] * self.n
        for k in range(1, min(n_lags, len(hist)) + 1):
            w = decay ** (k - 1)
            row = self.lag[k - 1][hist[-k]]
            for j in range(self.n):
                out[j] += w * row[j]
        return out

    def score_joint(self, hist):
        """Next-item estimate for the exact ordered pair, with backoff."""
        a, b = hist[-2], hist[-1]
        c = a * self.n + b
        row = self.joint[c]
        tot = self.joint_tot[c]
        back = self.lag[0][b]
        m = self.backoff
        return [(row[j] + m * back[j]) / (tot + m) for j in range(self.n)]


def rank_of(scores, target):
    """Pessimistic 1-based rank of the target (ties count against it)."""
    s = scores[target]
    return 1 + sum(1 for j, v in enumerate(scores) if j != target and v >= s)


def ndcg_at_k(ranks, k=10):
    """Mean NDCG@k with a single relevant item per case."""
    return sum(1.0 / math.log2(r + 1) if r <= k else 0.0 for r in ranks) / len(ranks)


def hit_at_k(ranks, k=10):
    """Mean hit rate at k."""
    return sum(1.0 for r in ranks if r <= k) / len(ranks)
