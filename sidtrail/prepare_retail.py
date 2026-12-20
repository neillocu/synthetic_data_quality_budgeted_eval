"""Optional UCI Online Retail (352) CSV adapter for SidTrail. Never downloads data."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile


EPOCH = datetime(1970, 1, 1)
CUTOFF = 1317427200  # 2011-10-01 00:00, in the spreadsheet's naive clock
DIM = 64


def read_zip(path):
    from openpyxl import load_workbook

    with ZipFile(path) as z:
        members = [p for p in z.namelist() if p.split("/")[-1] == "Online Retail.xlsx"]
        if len(members) != 1:
            raise ValueError("expected exactly one Online Retail.xlsx")
        with z.open(members[0]) as xlsx:
            book = load_workbook(xlsx, read_only=True, data_only=True, keep_links=False)
            try:
                rows = book.worksheets[0].iter_rows(values_only=True)
                header = next(rows, ())
                fields = ("InvoiceNo", "StockCode", "Description", "Quantity",
                          "InvoiceDate", "CustomerID")
                indices = [header.index(name) for name in fields]
                for row in rows:
                    yield tuple(row[i] for i in indices)
            finally:
                book.close()


def normalize(value):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip().upper()


def name_features(name):
    """Stable binary bag of words, L2-normalized. No learned test vocabulary."""
    tokens = re.findall(r"[A-Z0-9]+", name.upper())
    bins = {hashlib.sha256(t.encode()).digest()[0] % DIM for t in tokens}
    return [1 / math.sqrt(len(bins)) if i in bins else 0 for i in range(DIM)]


def representative(user, stamp, products):
    def priority(item):
        key = f"{user}|{stamp}|{item}".encode()
        return hashlib.sha256(key).digest(), item
    return min(products, key=priority)


def prepare(rows, out, limit=256):
    if not 2 <= limit <= 4096:
        raise ValueError("catalog limit must be between 2 and 4096")
    baskets = defaultdict(set)
    names = defaultdict(Counter)
    stats = Counter()
    for invoice, product, description, quantity, timestamp, customer in rows:
        stats["rows"] += 1
        user, item = normalize(customer), normalize(product)
        if (not normalize(invoice).isdigit() or not user.isdigit()
                or not re.fullmatch(r"[0-9]{5}[A-Z]{0,2}", item)
                or not isinstance(quantity, (int, float)) or not quantity > 0
                or not isinstance(timestamp, datetime)):
            stats["excluded_rows"] += 1
            continue
        stamp = int((timestamp - EPOCH).total_seconds())
        baskets[(stamp, user)].add(item)
        if stamp < CUTOFF and isinstance(description, str):
            name = " ".join(description.upper().split())
            if re.search("[A-Z0-9]", name):
                names[item][name] += 1

    # Count distinct training baskets, not quantities. Neither held-out frequency
    # nor held-out names influence the catalog, tie breaks or attributes.
    counts = Counter(i for (t, _), basket in baskets.items() if t < CUTOFF
                     for i in basket if i in names)
    catalog = set(sorted(counts, key=lambda i: (-counts[i], i))[:limit])
    if len(catalog) < 2:
        raise ValueError("insufficient training catalog")
    aliases = {}
    events = []
    train_items = set()
    for (t, user), basket in sorted(baskets.items()):
        segment = "train" if t < CUTOFF else "test"
        eligible = basket & catalog
        if not eligible:
            stats[f"skipped_{segment}_baskets"] += 1
            continue
        alias = aliases.setdefault(user, f"u{len(aliases) + 1:06d}")
        item = representative(alias, t, eligible)
        events.append((alias, item, t))
        stats[f"{segment}_baskets"] += 1
        if t < CUTOFF:
            train_items.add(item)
    if len(train_items) < 2 or not stats["test_baskets"]:
        raise ValueError("need two distinct training targets and at least one test basket")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "events.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["user", "item", "time"])
        writer.writerows(events)
    with (out / "items.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item"] + [f"x{i}" for i in range(DIM)])
        for item in sorted(catalog):
            name = min(names[item], key=lambda n: (-names[item][n], n))
            writer.writerow([item, *name_features(name)])
    return dict(stats, cutoff=CUTOFF, catalog=len(catalog), represented_train_items=len(train_items),
                pseudonymous_users=len(aliases), source="UCI Online Retail (352)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=256, help="training basket-frequency catalog size")
    args = parser.parse_args()
    try:
        result = prepare(read_zip(args.zip), args.out, args.limit)
    except (OSError, ValueError, ImportError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
