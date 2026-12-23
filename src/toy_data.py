"""Synthetic sequence generator (toy illustration on synthetic data only).

Inspired by Petrov et al., "Do Sequential Recommendation Benchmarks Really
Require Higher-Order Sequence Modelling?" (arXiv:2608.19833).
Every design choice below (group counts, rules, probabilities) is the toy's own.

Each item has a group g and a flavor f, with item id = g * n_flavors + f.
At every step the next item comes from one of three sources:

* noise (prob eps): a uniformly random item.
* joint rule (prob alpha, the "planted share"): the next group is
  (g[t-2] + g[t-1]) mod G and the flavor is random. With G = 7 and both
  groups uniform, neither history item alone (at lag 1, 2 or 3) says anything
  about the next group. Only the pair does. This is a joint, non-separable
  effect of two history items.
* pairwise rule (otherwise): the next item is one of three fixed successors
  of the last item (prob p_last) or of the item before it. Evidence from each
  history item adds up separately, so a pairwise scorer is well specified.
"""
import random

SUCC_WEIGHTS = (0.5, 0.3, 0.2)


class ToyWorld:
    """Holds the fixed successor table and samples user sequences."""

    def __init__(self, n_groups=7, n_flavors=6, seed=0):
        self.G = n_groups
        self.F = n_flavors
        self.n = n_groups * n_flavors
        rng = random.Random(seed)
        # Each item gets three preferred successors for the pairwise rule.
        self.succ = [rng.sample(range(self.n), len(SUCC_WEIGHTS)) for _ in range(self.n)]

    def group(self, item):
        """Group index of an item."""
        return item // self.F

    def next_item(self, rng, a, b, alpha, eps, p_last):
        """Sample the next item given a = item at t-2 and b = item at t-1."""
        if rng.random() < eps:
            return rng.randrange(self.n)
        if rng.random() < alpha:
            g = (self.group(a) + self.group(b)) % self.G
            return g * self.F + rng.randrange(self.F)
        src = b if rng.random() < p_last else a
        return rng.choices(self.succ[src], weights=SUCC_WEIGHTS)[0]

    def sample_users(self, n_users, length, alpha, eps=0.1, p_last=0.65, seed=0):
        """Return a list of synthetic item sequences, one per user."""
        rng = random.Random(seed)
        users = []
        for _ in range(n_users):
            seq = [rng.randrange(self.n), rng.randrange(self.n)]
            while len(seq) < length:
                seq.append(self.next_item(rng, seq[-2], seq[-1], alpha, eps, p_last))
            users.append(seq)
        return users
