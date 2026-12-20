"""Last-position causal self-attention with explicit gradients and Adam updates."""
import numpy as np


def normalize(x):
    centered = x - x.mean(axis=1, keepdims=True)
    inv = 1.0 / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-5)
    return centered * inv, inv


def norm_grad(dy, y, inv):
    return inv * (dy - dy.mean(axis=1, keepdims=True) - y * (dy * y).mean(axis=1, keepdims=True))


class SequenceModel:
    """All heads see the same input (past item IDs). Only the output tree changes."""
    def __init__(self, tree, window, seed, dim=24):
        self.tree = tree
        self.pad = len(tree.items)
        rng = np.random.default_rng(seed)
        self.p = {
            "item": rng.normal(scale=0.12, size=(self.pad + 1, dim)),
            "pos": rng.normal(scale=0.04, size=(window, dim)),
        }
        for key in ("q", "k", "v", "ff1", "ff2"):
            self.p[key] = rng.normal(scale=dim**-0.5, size=(dim, dim))
        self.p.update(tree.init_head(dim, rng))

    def forward(self, x):
        p = self.p
        z = p["item"][x] + p["pos"]
        q = z[:, -1] @ p["q"]
        keys, values = z @ p["k"], z @ p["v"]
        logits = np.einsum("bd,btd->bt", q, keys) / np.sqrt(q.shape[1])
        if np.any(x[:, -1] == self.pad):
            raise ValueError("expected a nonempty left-padded history")
        logits[x == self.pad] = -np.inf
        attn = np.exp(logits - logits.max(axis=1, keepdims=True))
        attn /= attn.sum(axis=1, keepdims=True)
        state, inv1 = normalize(z[:, -1] + np.einsum("bt,btd->bd", attn, values))
        ff = np.maximum(0, state @ p["ff1"])
        h, inv2 = normalize(state + ff @ p["ff2"])
        return h, (z, q, keys, values, attn, state, inv1, ff, inv2)

    def loss_and_grad(self, x, y):
        p = self.p
        h, cache = self.forward(x)
        z, q, keys, values, attn, state, inv1, ff, inv2 = cache
        loss, dh, grad = self.tree.loss(h, y, p)
        dr = norm_grad(dh, h, inv2)
        grad["ff2"] = ff.T @ dr
        da = (dr @ p["ff2"].T) * (ff > 0)
        grad["ff1"] = state.T @ da
        ds = norm_grad(dr + da @ p["ff1"].T, state, inv1)
        dv = attn[:, :, None] * ds[:, None, :]
        dw = np.einsum("bd,btd->bt", ds, values)
        dl = attn * (dw - (attn * dw).sum(axis=1, keepdims=True)) / np.sqrt(q.shape[1])
        dk = dl[:, :, None] * q[:, None, :]
        dq = np.einsum("bt,btd->bd", dl, keys)
        grad["q"] = z[:, -1].T @ dq
        grad["k"] = np.einsum("bti,btj->ij", z, dk)
        grad["v"] = np.einsum("bti,btj->ij", z, dv)
        dz = dv @ p["v"].T + dk @ p["k"].T
        dz[:, -1] += ds + dq @ p["q"].T
        grad["pos"] = dz.sum(axis=0)
        grad["item"] = np.zeros_like(p["item"])
        np.add.at(grad["item"], x, dz)
        return loss, grad

    def fit(self, x, y, seed, epochs=5, batch=128, lr=0.004):
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(w) for k, w in self.p.items()}
        curve = []
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(x))
            total = 0.0
            for lo in range(0, len(x), batch):
                idx = order[lo:lo + batch]
                loss, grads = self.loss_and_grad(x[idx], y[idx])
                if not np.isfinite(loss):
                    raise FloatingPointError("loss diverged")
                total += loss * len(idx)
                step += 1
                for name, g in grads.items():
                    m[name] = 0.9 * m[name] + 0.1 * g
                    v[name] = 0.999 * v[name] + 0.001 * g**2
                    scale = lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
                    self.p[name] -= scale * m[name] / (np.sqrt(v[name]) + 1e-8)
            curve.append(total / len(x))
        return curve
