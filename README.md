# How much joint structure before pairwise scoring falls behind

On synthetic sequences with a tunable share of a joint two-item rule, the demo sweeps that share and shows where a scorer that reads the exact recent pair starts to outrank a recency-weighted pairwise scorer.

Inspired by Petrov et al., Do Sequential Recommendation Benchmarks Really Require Higher-Order Sequence Modelling? (arXiv:2608.19833). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/pairwise-sufficiency-toy-probe-9833/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Popularity NDCG@10, share 0 | 0.2222 |
| Last item NDCG@10, share 0 | 0.5835 |
| Pairwise (3 lags) NDCG@10, share 0 | 0.615 |
| Joint pair context NDCG@10, share 0 | 0.5947 |
| Pairwise (3 lags) NDCG@10, share 0.5 | 0.3678 |
| Joint pair context NDCG@10, share 0.5 | 0.3886 |
| Pairwise (3 lags) NDCG@10, share 1 | 0.1212 |
| Joint pair context NDCG@10, share 1 | 0.4154 |
| Joint minus pairwise NDCG@10 gap, share 0 | -0.0203 |
| Joint minus pairwise NDCG@10 gap, share 1 | 0.2942 |
| Share where joint first leads pairwise (interpolated) | 0.42 |
| Tool used to draw the figure | builtin_png |

- With no planted joint structure (share 0.0), the recency-weighted pairwise scorer ranked slightly better than joint pair context, with NDCG@10 of 0.615 versus 0.595.
- As the planted share rose, joint pair context first pulled ahead of pairwise at an interpolated share of 0.42, and by share 0.5 the gap was +0.021.
- At share 1.0, where only the pair predicts the next group, pairwise fell to 0.121 while joint pair context held at 0.415, a gap of 0.294.
- The simpler scorers also fell steadily as the share rose. Popularity went from 0.222 to 0.111 and last item went from 0.584 to 0.110.

## Limits

- This is a toy illustration on synthetic sequences the code generates (1000 users x 20 items each), not the researcher's data.
- It averages only 3 seeds and uses four simple counting scorers, so it is not a test of the paper's method or models.
- The joint rule (sum of the last two groups modulo 7) is one hand-picked kind of non-separable structure, and real data may behave differently.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
