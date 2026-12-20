"""Warm-catalog evaluation. Retrieval sees histories but never labels."""
from collections import Counter
import numpy as np


def baselines(split, k):
    n = len(split.counts)
    prior = split.counts / split.counts.sum()
    pop = np.argsort(-prior, kind="stable")[:k]
    transitions = np.zeros((n, n))
    np.add.at(transitions, (split.train_x[:, -1], split.train_y), 1)
    order = np.argsort(-(transitions + 5 * prior), axis=1, kind="stable")
    return {"popular": np.tile(pop, (len(split.test_y), 1)),
            "markov": order[split.test_x[:, -1], :k]}


def metrics(split, top):
    match = top == split.test_y[:, None]
    hit = match.any(axis=1).astype(float)
    relevant = split.tail[split.test_y]
    result = {
        "recall_at_20": float(hit.mean()),
        "ndcg_at_20": float((match / np.log2(np.arange(top.shape[1]) + 2)).sum(axis=1).mean()),
        "coverage_at_20": len(np.unique(top)) / len(split.counts),
    }
    if relevant.any():
        result["tail_recall_at_20"] = float(hit[relevant].mean())
    return result, hit


def evaluate(model, split, beam, k, collision=None):
    """Attribute misses and audit pruning against exhaustive decoding."""
    tree = model.tree
    n = len(tree.items)
    widths = [n] if collision is None else sorted({k, min(n, beam), n})
    trace_counts = {w: Counter() for w in widths}
    predictions = {w: [] for w in widths}
    # Bound the padded prefix table for catalogs with highly skewed buckets.
    largest = max(edges.size for edges in tree.children)
    batch = max(1, min(128, 500000 // largest))
    for start in range(0, len(split.test_x), batch):
        sl = slice(start, start + batch)
        hidden, _ = model.forward(split.test_x[sl])
        for w in widths:
            order, _, trace = tree.decode(hidden, model.p, w)
            predictions[w].append(order[:, :k])
            if collision is None:
                continue
            y = split.test_y[sl]
            alive = np.ones(len(y), dtype=bool)
            counts = trace_counts[w]
            for d, prefixes in enumerate(trace, 1):
                survived = np.any(prefixes == tree.path[y, d, None], axis=1)
                counts[f"pruned_at_{d}"] += int((alive & ~survived).sum())
                alive = survived
            hit = (order[:, :k] == y[:, None]).any(axis=1)
            counts["rank_below_k"] += int((alive & ~hit).sum())
            counts["hit"] += int(hit.sum())
    rankings = {w: np.vstack(rows) for w, rows in predictions.items()}
    exact, exact_hit = metrics(split, rankings[n])
    report = {}
    chosen = n if collision is None else min(n, beam)
    result, hit = metrics(split, rankings[chosen])
    if collision is not None:
        report["exhaustive"] = exact
        report["beam"] = {}
        for w in widths:
            _, got = metrics(split, rankings[w])
            report["beam"][str(w)] = {
                **trace_counts[w],
                "lost_exact_hits": int(((exact_hit == 1) & (got == 0)).sum()),
                "gained_vs_exact": int(((exact_hit == 0) & (got == 1)).sum()),
            }
        collided = collision[split.test_y]
        report["code_buckets"] = {}
        for name, flag in [("shared", collided), ("unique", ~collided)]:
            report["code_buckets"][name] = {
                "examples": int(flag.sum()), "hits": int(hit[flag].sum())
            }
    return result, hit, report


def paired_interval(users, diff, seed, repeats=1000):
    """Cluster bootstrap: all occurrences of a sampled user travel together."""
    _, index = np.unique(users, return_inverse=True)
    sums = np.bincount(index, weights=diff)
    sizes = np.bincount(index)
    report = {"users": len(sizes), "examples": len(diff)}
    if len(diff):
        report["delta"] = float(diff.mean())
    if len(sizes) < 2:
        return report
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, repeats, 32):
        samples = rng.integers(len(sizes), size=(min(32, repeats - start), len(sizes)))
        values.extend(sums[samples].sum(axis=1) / sizes[samples].sum(axis=1))
    report["ci95"] = np.quantile(values, [0.025, 0.975]).tolist()
    return report
