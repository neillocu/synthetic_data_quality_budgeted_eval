import csv
from datetime import datetime
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from data import make_split, read_csv
from prepare_retail import CUTOFF, name_features, prepare, read_zip


class RetailTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(dir=".")
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        d = datetime(2011, 9, 10)
        t = datetime(2011, 10, 1)
        self.rows = [
            (111, 12345, "RED MUG", 1, d, 90876),
            (112, "23456a", "TEA TRAY", 2, datetime(2011, 9, 12), 90876),
            (113, 12345, "RED MUG", 1, datetime(2011, 9, 13), 90876),
            (114, "23456a", "TEA TRAY", 1, datetime(2011, 9, 13), 90876),
            (115, 12345, "DIFFERENT NAME", 1, t, 90876),
            ("C111", 34567, "VOID", 1, d, 90876),
            (116, 34567, "VOID", -1, d, 90876),
            (117, 34567, "VOID", 1, d, None),
            (118, "POST", "DELIVERY", 1, d, 90876),
        ]

    def test_cancellations_ties_aliases_and_chronological_split(self):
        stat = prepare(self.rows, self.out)
        self.assertEqual(stat["excluded_rows"], 4)
        self.assertEqual(stat["train_baskets"], 3)
        self.assertEqual(stat["test_baskets"], 1)
        events, vectors = read_csv(self.out / "events.csv", self.out / "items.csv")
        self.assertEqual(set(vectors), {"12345", "23456A"})
        self.assertEqual({u for _, u, _ in events}, {"u000001"})
        self.assertEqual(make_split(events, vectors, cutoff=CUTOFF).stats["test"], 1)

    def test_reordering_rows_and_future_drift_cannot_change_train(self):
        prepare(self.rows, self.out, limit=2)
        before = (self.out / "events.csv").read_bytes()
        features = (self.out / "items.csv").read_bytes()
        extras = []
        for day in range(2, 20):
            date = datetime(2011, 10, day)
            extras += [(555, 99999, "FUTURE", 100, date, 11223),
                       (556, 12345, "OVERRIDE", 100, date, 11223)]
        prepare(reversed(self.rows + extras), self.out, limit=2)
        self.assertTrue((self.out / "events.csv").read_bytes().startswith(before))
        self.assertEqual((self.out / "items.csv").read_bytes(), features)
        with (self.out / "items.csv").open(encoding="utf-8") as f:
            row = next(csv.DictReader(f))
        self.assertEqual([float(row[f"x{i}"]) for i in range(64)], name_features("RED MUG"))

    @unittest.skipUnless(find_spec("openpyxl"), "optional openpyxl dependency")
    def test_nested_xlsx_stream(self):
        from openpyxl import Workbook

        book = Workbook()
        sheet = book.active
        sheet.append(["InvoiceNo", "StockCode", "Description", "Quantity",
                      "InvoiceDate", "UnitPrice", "CustomerID", "Country"])
        for row in self.rows:
            sheet.append([*row[:-1], 123.45, row[-1], "UK"])
        buffer = BytesIO()
        book.save(buffer)
        book.close()
        path = self.out / "in.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("dir/Online Retail.xlsx", buffer.getvalue())
        self.assertEqual(list(read_zip(path)), self.rows)
