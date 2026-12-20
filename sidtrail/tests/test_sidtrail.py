import unittest

from run import experiment
from codes import Tree, encode
from data import make_split, read_csv, synthetic
from evaluate import metrics, paired_interval
from model import SequenceModel
import numpy as np

from pathlib import Path
from tempfile import TemporaryDirectory


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.stream = [(0, "a", "x"), (1, "a", "y"), (2, "a", "x"),
                       (3, "a", "z"), (4, "a", "y"), (5, "b", "x")]
        self.attrs = {"x": [0.0], "y": [1.0], "z": [99999.0]}

    def test_future_only_features_and_items_never_enter_train(self):
        a = make_split(self.stream, self.attrs, 2, cutoff=2)
        b = make_split(self.stream + [(6, "a", "x")], self.attrs, 2, cutoff=2)
        np.testing.assert_array_equal(a.vectors, [[0], [1]])
        for name in ("train_x", "train_y", "counts", "tail", "vectors"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        self.assertEqual(a.stats["skipped_test"], {"empty_history": 1, "unknown_item": 1})
        np.testing.assert_array_equal(a.train_x, [[2, 0]])
        np.testing.assert_array_equal(a.test_x, [[0, 1], [1, 0]])
        np.testing.assert_array_equal(a.test_y, [0, 1])

    def test_timestamp_ties_rejected_for_same_user_only(self):
        with self.assertRaisesRegex(ValueError, "unique per user"):
            make_split(self.stream + [(1, "a", "x")], self.attrs, cutoff=2)
        make_split(self.stream + [(1, "c", "x")], self.attrs, cutoff=2)

    def test_csv_rejects_nonfinite_and_duplicate_features(self):
        with TemporaryDirectory() as d:
            events = Path(d, "events.csv")
            items = Path(d, "items.csv")
            events.write_text("user,item,time\na,x,1\n", encoding="utf-8")
            items.write_text("item,v\nx,2\n", encoding="utf-8")
            self.assertEqual(read_csv(events, items)[0], [(1, "a", "x")])
            for bad in ("x,nan", "x,2\nx,3"):
                items.write_text("item,v\n" + bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_csv(events, items)


class CodeTests(unittest.TestCase):
    def test_constant_features_yield_one_bucket_and_unique_suffixes(self):
        c, collision, stats = encode(np.ones((8, 3)), 13)
        self.assertTrue(collision.all())
        self.assertEqual(stats["pre_suffix_unique"], 1)
        self.assertEqual(len(np.unique(c, axis=0)), 8)
        with self.assertRaises(ValueError):
            Tree(c[:, :-1])

    def test_permutation_preserves_valid_prefix_tree(self):
        c, _, _ = encode(np.random.default_rng(1).normal(size=(100, 4)), 7)
        a, b = Tree(c), Tree(c[::-1])
        for x, y in zip(a.children, b.children):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a.path, b.path[::-1])

    def test_probabilities_normalized_and_pruning_can_hide_best_leaf(self):
        # Branch A has mass .6 split in two. The unique leaf in B has mass .4.
        tree = Tree([[0, 0], [0, 1], [1, 0]])
        params = {"edge0": np.array([[0, np.log(0.6)], [0, np.log(0.4)]]),
                  "edge1": np.zeros((3, 2))}
        h = np.zeros((1, 1))
        narrow, _, _ = tree.decode(h, params, 1)
        full, scores, _ = tree.decode(h, params, 3)
        self.assertEqual(narrow[0, 0], 0)
        self.assertEqual(full[0, 0], 2)
        np.testing.assert_allclose(np.exp(scores[0]), [0.4, 0.3, 0.3])
        self.assertEqual(set(full[0]), {0, 1, 2})
        with self.assertRaises(ValueError):
            tree.decode(h, params, 0)

    def test_backprop_matches_finite_differences(self):
        tree = Tree([[0, 0], [0, 1], [1, 0], [1, 1]])
        model = SequenceModel(tree, 3, 1, dim=6)
        x = np.array([[4, 0, 1], [2, 3, 0], [4, 4, 3]])
        y = np.array([0, 1, 2])
        _, grads = model.loss_and_grad(x, y)
        np.testing.assert_allclose(grads["item"][4], 0)
        eps = 1e-6
        for key, param in model.p.items():
            ix = np.unravel_index(np.abs(grads[key]).argmax(), param.shape)
            value = param[ix]
            param[ix] = value + eps
            plus = model.loss_and_grad(x, y)[0]
            param[ix] = value - eps
            minus = model.loss_and_grad(x, y)[0]
            param[ix] = value
            self.assertAlmostEqual(grads[key][ix], (plus - minus) / (2 * eps),
                                   places=6, msg=key)


class EvaluationTests(unittest.TestCase):
    def test_group_bootstrap_ignores_empty_groups(self):
        self.assertEqual(paired_interval([], [], 1), {"users": 0, "examples": 0})
        self.assertNotIn("ci95", paired_interval(["a", "a"], np.ones(2), 1))
        self.assertEqual(paired_interval(["a", "b"], np.ones(2), 1)["ci95"], [1.0, 1.0])

    def test_single_target_ndcg_and_absent_tail(self):
        split = make_split(*synthetic(4, users=4, steps=8))
        split.tail[:] = False
        y = split.test_y
        top = np.column_stack([(y + 1) % len(split.counts), y])
        scores, _ = metrics(split, top)
        self.assertNotIn("tail_recall_at_20", scores)
        self.assertEqual(scores["recall_at_20"], 1)
        self.assertAlmostEqual(scores["ndcg_at_20"], 1 / np.log2(3))

    def test_end_to_end_reproducibility_and_pruning_accounting(self):
        stream = synthetic(4, users=12, steps=12)
        first = experiment(*stream, 6, epochs=1)
        self.assertEqual(first, experiment(*stream, 6, epochs=1))
        self.assertEqual(set(first["metrics"]), {"popular", "markov", "attention",
                                                  "semantic", "permuted"})
        for report in first["diagnostics"].values():
            for width, row in report["beam"].items():
                pruned = sum(v for k, v in row.items() if k.startswith("pruned_at_"))
                total = first["split"]["test"]
                self.assertEqual(pruned + row["rank_below_k"] + row["hit"], total)
                exact_hits = row["hit"] + row["lost_exact_hits"] - row["gained_vs_exact"]
                self.assertAlmostEqual(exact_hits / total, report["exhaustive"]["recall_at_20"])
                if int(width) == first["split"]["catalog"]:
                    self.assertEqual(pruned, 0)


if __name__ == "__main__":
    unittest.main()
