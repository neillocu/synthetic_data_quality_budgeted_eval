"""Synthetic stream, CSV reader and a strict global-time next-item task."""
from collections import Counter, defaultdict, deque
import csv
from dataclasses import dataclass

import numpy as np


@dataclass
class Split:
    train_x: np.ndarray
    train_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    test_users: np.ndarray
    vectors: np.ndarray
    counts: np.ndarray
    tail: np.ndarray
    stats: dict


def synthetic(seed, users=144, steps=40):
    """A repeatable catalog with imperfectly aligned interests and attributes."""
    rng = np.random.default_rng(seed)
    groups, per_group = 10, 24
    centers = rng.normal(size=(groups, 12))
    vectors = np.repeat(centers, per_group, axis=0)
    vectors += rng.normal(scale=0.55, size=vectors.shape)
    attrs = {str(i): v for i, v in enumerate(vectors)}
    popularity = 1.0 / np.arange(1, per_group + 1) ** 0.85
    popularity /= popularity.sum()
    events = []
    for u in range(users):
        interests = rng.choice(groups, 3, replace=False)
        topic = interests[0]
        for t in range(steps):
            if rng.random() < 0.32:
                topic = rng.choice(interests) if rng.random() < 0.8 else rng.integers(groups)
            item = topic * per_group + rng.choice(per_group, p=popularity)
            events.append((t, str(u), str(item)))
    return events, attrs


def read_csv(events_path, items_path):
    """Require integer times and a fixed-dimensional static vector per item."""
    events, attrs = [], {}
    with open(events_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, []) != ["user", "item", "time"]:
            raise ValueError("expected CSV header user,item,time")
        for line, row in enumerate(reader, 2):
            if len(row) != 3 or not all(x.strip() for x in row):
                raise ValueError(f"bad event at line {line}")
            events.append((int(row[2]), row[0], row[1]))
    with open(items_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        if len(header) < 2 or header[0] != "item" or len(set(header)) != len(header):
            raise ValueError("expected item and unique numeric feature columns")
        for line, row in enumerate(reader, 2):
            if len(row) != len(header) or not row[0].strip() or row[0] in attrs:
                raise ValueError(f"bad or duplicate item at line {line}")
            vector = np.array(row[1:], dtype=float)
            if not np.isfinite(vector).all():
                raise ValueError(f"non-finite feature at line {line}")
            attrs[row[0]] = vector
    return events, attrs


def make_split(events, attrs, context=8, cutoff=None):
    """The model stays frozen after cutoff; history can observe earlier test events."""
    if context < 1:
        raise ValueError("context must be positive")
    times = sorted({t for t, _, _ in events})
    if len(times) < 2:
        raise ValueError("need at least two distinct times")
    if cutoff is None:
        cutoff = times[int(len(times) * 0.8)]
    if not times[0] < cutoff <= times[-1]:
        raise ValueError("cutoff gives an empty train or test period")

    counts = Counter(i for t, _, i in events if t < cutoff)
    item_ids = sorted(counts)
    catalog = {item: i for i, item in enumerate(item_ids)}
    if len(catalog) < 2:
        raise ValueError("train catalog needs at least two items")
    if not catalog.keys() <= attrs.keys():
        raise ValueError("missing static features for a training item")
    freq = np.array([counts[i] for i in item_ids])
    vectors = np.stack([attrs[i] for i in item_ids])
    threshold = np.sort(freq)[int(np.ceil(len(freq) * 0.8)) - 1]
    history = defaultdict(lambda: deque(maxlen=context))
    last_time = {}
    train, test, test_users = [], [], []
    dropped = Counter(unknown_item=0, empty_history=0)
    for t, user, item in sorted(events):
        if last_time.get(user) == t:
            raise ValueError("timestamps must be unique per user")
        last_time[user] = t
        if item not in catalog:
            dropped["unknown_item"] += 1
            continue
        past = history[user]
        target = catalog[item]
        if past:
            # The last index is reserved for left padding; 0 is a real item.
            row = [len(catalog)] * (context - len(past)) + list(past) + [target]
            if t < cutoff:
                train.append(row)
            else:
                test.append(row)
                test_users.append(user)
        elif t >= cutoff:
            dropped["empty_history"] += 1
        past.append(target)
    if not train or not test:
        raise ValueError("need next-item examples on both sides of cutoff")

    a, b = np.asarray(train), np.asarray(test)
    tail = freq <= threshold
    stats = dict(cutoff=int(cutoff), catalog=len(catalog), train=len(train), test=len(test),
                 test_users=len(set(test_users)), tail_max_count=int(threshold),
                 tail_items=int(tail.sum()), tail_test=int(tail[b[:, -1]].sum()),
                 skipped_test=dict(dropped))
    return Split(a[:, :-1], a[:, -1], b[:, :-1], b[:, -1], np.asarray(test_users),
                 vectors, freq, tail, stats)
