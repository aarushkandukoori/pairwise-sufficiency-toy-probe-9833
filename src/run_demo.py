"""Entry point: python3 src/run_demo.py (toy illustration on synthetic data).

Inspired by Petrov et al., "Do Sequential Recommendation Benchmarks Really
Require Higher-Order Sequence Modelling?" (arXiv:2608.19833).

Question asked of the toy: if a known share of joint (non-separable) two-item
structure is planted into synthetic sequences, at what share does a scorer
that reads the exact recent pair start to rank the next item better than a
recency-weighted pairwise scorer? Below that share, the toy data gives a
pairwise scorer what it needs, even though item order clearly matters.

Runs with the Python standard library alone. matplotlib draws the figure if
it is installed, otherwise a small built-in PNG writer draws the same chart.
Nothing here reproduces or tests any published number.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from toy_data import ToyWorld  # noqa: E402
from probes import CountScorers, rank_of, ndcg_at_k, hit_at_k  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results")

SEEDS = (11, 22, 33)
SHARES = [i / 10 for i in range(11)]
N_USERS, SEQ_LEN = 1000, 20
N_LAGS, DECAY = 3, 0.5
POP, LAST, PAIR, JOINT = "popularity", "last item", "pairwise (3 lags)", "joint pair context"
MODELS = (POP, LAST, PAIR, JOINT)
# (matplotlib linestyle, matplotlib marker, fallback dash, fallback marker)
STYLE = {
    POP: (":", "x", (2, 4), "cross"),
    LAST: ("--", "o", (10, 5), "circle"),
    PAIR: ("-", "s", None, "square"),
    JOINT: ("-.", "D", (12, 4, 3, 4), "diamond"),
}


def evaluate(world, share, data_seed):
    """Fit all scorers on training prefixes, rank each user's held-out last item."""
    users = world.sample_users(N_USERS, SEQ_LEN, share, seed=data_seed)
    scorers = CountScorers(world.n, max_lag=N_LAGS).fit([u[:-1] for u in users])
    ranks = {m: [] for m in MODELS}
    for u in users:
        hist, target = u[:-1], u[-1]
        ranks[POP].append(rank_of(scorers.score_popularity(hist), target))
        ranks[LAST].append(rank_of(scorers.score_pairwise(hist, 1, DECAY), target))
        ranks[PAIR].append(rank_of(scorers.score_pairwise(hist, N_LAGS, DECAY), target))
        ranks[JOINT].append(rank_of(scorers.score_joint(hist), target))
    return {m: (ndcg_at_k(r), hit_at_k(r)) for m, r in ranks.items()}


def crossover(xs, gaps):
    """Interpolated share where joint minus pairwise NDCG first turns positive."""
    if gaps[0] > 0:
        return "joint leads at 0"
    for i in range(1, len(xs)):
        if gaps[i] > 0:
            g0, g1 = gaps[i - 1], gaps[i]
            return round(xs[i - 1] + (xs[i] - xs[i - 1]) * (-g0) / (g1 - g0), 3)
    return "none"


def plot_matplotlib(path, ndcg):
    """Draw the figure with matplotlib (Agg backend), 900x600 px."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=120)
    for m in MODELS:
        ls, mk, _, _ = STYLE[m]
        ax.plot(SHARES, ndcg[m], linestyle=ls, marker=mk, color="black", label=m,
                markerfacecolor="white" if mk == "o" else "black", markersize=5)
    ax.set_xlabel("share of steps driven by the joint two-item rule")
    ax.set_ylabel("NDCG@10 on held-out last item")
    ax.set_title("Pairwise vs joint-context scoring as planted higher-order share grows\n"
                 "(toy, synthetic data, mean of %d seeds)" % len(SEEDS), fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.1, right=0.72, bottom=0.12, top=0.87)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_fallback(path, ndcg):
    """Draw the same chart with the standard-library PNG writer."""
    from png_fallback import line_chart
    series = [(m, ndcg[m], STYLE[m][2], STYLE[m][3]) for m in MODELS]
    line_chart(path, SHARES, series,
               "TOY NDCG@10 VS PLANTED HIGHER-ORDER SHARE (SYNTHETIC DATA)",
               "SHARE OF STEPS FROM THE JOINT TWO-ITEM RULE",
               "NDCG@10, HELD-OUT LAST ITEM")


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    ndcg = {m: [] for m in MODELS}
    hr = {m: [] for m in MODELS}
    for share in SHARES:
        acc = {m: [0.0, 0.0] for m in MODELS}
        for s in SEEDS:
            res = evaluate(ToyWorld(seed=s), share, data_seed=s + 1)
            for m in MODELS:
                acc[m][0] += res[m][0] / len(SEEDS)
                acc[m][1] += res[m][1] / len(SEEDS)
        for m in MODELS:
            ndcg[m].append(acc[m][0])
            hr[m].append(acc[m][1])

    gaps = [j - p for j, p in zip(ndcg[JOINT], ndcg[PAIR])]
    cross = crossover(SHARES, gaps)

    print("Toy illustration on synthetic data. NDCG@10 (HR@10) on held-out last item,")
    print("mean of %d seeds, %d users x %d items each." % (len(SEEDS), N_USERS, SEQ_LEN))
    print("share  popularity     last item      pairwise(3)    joint pair     joint-pair gap")
    for i, sh in enumerate(SHARES):
        cells = "  ".join("%.3f (%.3f)" % (ndcg[m][i], hr[m][i]) for m in MODELS)
        print("%4.1f   %s  %+.3f" % (sh, cells, gaps[i]))
    print("Share where joint pair context first leads pairwise (interpolated): %s" % cross)

    fig_path = os.path.join(OUT, "figure.png")
    try:
        plot_matplotlib(fig_path, ndcg)
        backend = "matplotlib"
    except Exception:
        plot_fallback(fig_path, ndcg)
        backend = "builtin_png"
    print("Figure written with %s to %s" % (backend, fig_path))

    r4 = lambda v: round(v, 4)  # noqa: E731
    results = {
        "ndcg_pop_s0": r4(ndcg[POP][0]),
        "ndcg_last_s0": r4(ndcg[LAST][0]),
        "ndcg_pair_s0": r4(ndcg[PAIR][0]),
        "ndcg_joint_s0": r4(ndcg[JOINT][0]),
        "ndcg_pair_s05": r4(ndcg[PAIR][5]),
        "ndcg_joint_s05": r4(ndcg[JOINT][5]),
        "ndcg_pair_s1": r4(ndcg[PAIR][-1]),
        "ndcg_joint_s1": r4(ndcg[JOINT][-1]),
        "gap_s0": r4(gaps[0]),
        "gap_s1": r4(gaps[-1]),
        "crossover_share": cross,
        "figure_backend": backend,
    }
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Results written to %s (%.1f s)" % (os.path.join(OUT, "results.json"), time.time() - t0))


if __name__ == "__main__":
    main()
