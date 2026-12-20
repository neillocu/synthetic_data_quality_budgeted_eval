"""Train-only residual quantization and conditional prediction over a prefix tree."""
import numpy as np


def encode(features, seed, bins=12, levels=2, iterations=12):
    """Residual k-means with k-means++ initialization and deterministic tie breaking."""
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or len(x) == 0:
        raise ValueError("expected a finite matrix of item attributes")
    if min(bins, levels, iterations) < 1:
        raise ValueError("quantizer parameters must be positive")
    rng = np.random.default_rng(seed)
    residual = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8)
    tokens, errors = [], []
    for _ in range(levels):
        centers = [residual[rng.integers(len(x))]]
        distances = np.full(len(x), np.inf)
        while len(centers) < min(bins, len(x)):
            distances = np.minimum(distances, ((residual - centers[-1]) ** 2).sum(axis=1))
            if distances.sum() <= 1e-12:
                break
            centers.append(residual[rng.choice(len(x), p=distances / distances.sum())])
        centers = np.asarray(centers)
        for _ in range(iterations):
            # Avoid a catalog × bins × features temporary matrix.
            label = (np.square(centers).sum(axis=1) - 2 * residual @ centers.T).argmin(axis=1)
            weights = np.bincount(label, minlength=len(centers))
            sums = np.zeros_like(centers)
            np.add.at(sums, label, residual)
            centers = np.divide(sums, weights[:, None], out=centers, where=weights[:, None] > 0)
        residual = residual - centers[label]
        errors.append(float(np.mean(residual**2)))
        tokens.append(label)
    base = np.column_stack(tokens)
    _, group, sizes = np.unique(base, axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()
    suffix = np.zeros(len(group), dtype=int)
    seen = np.zeros(len(sizes), dtype=int)
    for i, g in enumerate(group):
        suffix[i] = seen[g]
        seen[g] += 1
    collision = sizes[group] > 1
    stats = dict(pre_suffix_unique=len(sizes), collision_rate=float(collision.mean()),
                 largest_bucket=int(sizes.max()), residual_mse=errors)
    return np.column_stack([base, suffix]), collision, stats


def log_softmax(values):
    centered = values - values.max(axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


class Tree:
    """Each edge is a local logit; edges are numbered by child prefix."""
    def __init__(self, codes):
        codes = np.asarray(codes)
        if codes.ndim != 2 or not codes.size or len(np.unique(codes, axis=0)) != len(codes):
            raise ValueError("codes must be a non-empty matrix of unique rows")
        self.codes = codes
        self.path = np.zeros((len(codes), codes.shape[1] + 1), dtype=int)
        self.children = []
        for d in range(codes.shape[1]):
            _, first, inverse = np.unique(codes[:, :d+1], axis=0,
                                          return_index=True, return_inverse=True)
            self.path[:, d + 1] = inverse.ravel()
            # Sorted prefixes make the children of a parent consecutive.
            parent = self.path[first, d]
            sizes = np.bincount(parent)
            offsets = sizes.cumsum() - sizes
            slots = np.arange(sizes.max())
            edges = offsets[:, None] + slots
            edges[slots[None, :] >= sizes[:, None]] = -1
            self.children.append(edges)
        self.items = np.argsort(self.path[:, -1])

    def init_head(self, dim, rng):
        return {f"edge{d}": rng.normal(scale=0.04, size=(int(edges.max()) + 1, dim + 1))
                for d, edges in enumerate(self.children)}

    def loss(self, h, targets, params):
        """Teacher-forced negative log likelihood and its exact gradient."""
        z = np.column_stack([h, np.ones(len(h))])
        grad_z = np.zeros_like(z)
        grads, nll = {}, 0.0
        for d, edges in enumerate(self.children):
            name = f"edge{d}"
            w = params[name]
            if d == 0:  # Also handles the full-catalog attention baseline.
                logp = log_softmax(z @ w.T)
                positive = (np.arange(len(z)), self.path[targets, 1])
                nll -= logp[positive].mean()
                delta = np.exp(logp)
                delta[positive] -= 1
                delta /= len(z)
                grad_z += delta @ w
                grads[name] = delta.T @ z
                continue
            choices = edges[self.path[targets, d]]
            valid = choices >= 0
            logits = np.einsum("bd,bkd->bk", z, w[choices])
            logp = log_softmax(np.where(valid, logits, -np.inf))
            positive = choices == self.path[targets, d+1, None]
            nll -= logp[positive].mean()
            delta = (np.exp(logp) - positive) / len(h)
            grad_z += np.einsum("bk,bkd->bd", delta, w[choices])
            grads[name] = np.zeros_like(w)
            np.add.at(grads[name], choices, delta[:, :, None] * z[:, None, :])
        return float(nll), grad_z[:, :-1], grads

    def decode(self, h, params, width):
        """Return ranked items, path log probabilities and surviving prefixes by depth."""
        if width < 1:
            raise ValueError("beam width must be positive")
        z = np.column_stack([h, np.ones(len(h))])
        beam = np.zeros((len(z), 1), dtype=int)
        scores = np.zeros_like(beam, dtype=float)
        trace = []
        for d, edges in enumerate(self.children):
            choices = edges[beam]
            logits = (z @ params[f"edge{d}"].T)[np.arange(len(z))[:, None, None], choices]
            logp = log_softmax(np.where(choices >= 0, logits, -np.inf))
            candidates = (scores[:, :, None] + logp).reshape(len(z), -1)
            keep = min(width, int(edges.max()) + 1)
            idx = np.argsort(-candidates, axis=1, kind="stable")[:, :keep]
            scores = np.take_along_axis(candidates, idx, axis=1)
            beam = np.take_along_axis(choices.reshape(len(z), -1), idx, axis=1)
            trace.append(beam)
        return self.items[beam], scores, trace
