"""Train and evaluate next-item models on a common, frozen time split."""
import argparse
import json
import os
from pathlib import Path

# Small matrix products are faster without BLAS worker scheduling.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from codes import Tree, encode
from data import make_split, read_csv, synthetic
from evaluate import baselines, evaluate, metrics, paired_interval
from model import SequenceModel


def experiment(events, attrs, seed, epochs=5, beam=32, cutoff=None):
    split = make_split(events, attrs, cutoff=cutoff)
    n = len(split.counts)
    if n > 4096:
        raise ValueError("reference implementation needs <=4096 train items; use a smaller catalog")
    k = min(n, 20)
    if beam < k or epochs < 1:
        raise ValueError("beam must cover top-k, epochs must be positive")
    codes, collision, stats = encode(split.vectors, seed)
    perm = np.random.default_rng(seed + 1).permutation(n)
    result = {
        "config": dict(seed=seed, epochs=epochs, beam=beam, k=k, context=split.train_x.shape[1]),
        "split": split.stats, "quantizer": stats, "metrics": {}, "train_nll": {}, "diagnostics": {},
    }
    hits = {}
    for name, top in baselines(split, k).items():
        result["metrics"][name], hits[name] = metrics(split, top)
    assignments = [
        ("attention", np.arange(n)[:, None], None),
        ("semantic", codes, collision),
        ("permuted", codes[perm], collision[perm]),
    ]
    for name, c, shared in assignments:
        model = SequenceModel(Tree(c), split.train_x.shape[1], seed + 2)
        curve = model.fit(split.train_x, split.train_y, seed + 3, epochs=epochs)
        result["train_nll"][name] = curve
        scores, hits[name], report = evaluate(model, split, beam, k, shared)
        result["metrics"][name] = scores
        if report:
            result["diagnostics"][name] = report
    mask = split.tail[split.test_y]
    delta = hits["semantic"] - hits["permuted"]
    result["semantic_minus_permuted"] = {
        "recall_at_20": paired_interval(split.test_users, delta, seed + 4),
        "tail_recall_at_20": paired_interval(split.test_users[mask], delta[mask], seed + 4),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--beam", type=int, default=32)
    parser.add_argument("--events", type=Path, help="CSV: user,item,time")
    parser.add_argument("--items", type=Path, help="CSV: item,x1,...,xd")
    parser.add_argument("--cutoff", type=int, help="first held-out timestamp, inclusive")
    parser.add_argument("--output", type=Path, help="JSON destination, default stdout")
    args = parser.parse_args()
    if bool(args.events) != bool(args.items):
        parser.error("provide both --events and --items")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.output and args.output.resolve() in {f.resolve() for f in (args.events, args.items) if f}:
        parser.error("output must differ from inputs")
    try:
        stream = read_csv(args.events, args.items) if args.events else synthetic(args.seed)
        result = experiment(*stream, args.seed, args.epochs, args.beam, args.cutoff)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    result["data"] = "external_csv" if args.events else "synthetic"
    text = json.dumps(result, indent=2, allow_nan=False, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
