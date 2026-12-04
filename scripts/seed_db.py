"""Create data/shop.db with 5 customers and 15 orders (recreated from scratch each run).

Usage: uv run python scripts/seed_db.py [--db path]
"""

import argparse
import sqlite3
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "shop.db"

CUSTOMERS = [  # id, name, email, zip
    ("C001", "Aarav Mehta", "aarav.mehta@example.com", "30301"),
    ("C002", "Priya Nair", "priya.nair@example.com", "60601"),
    ("C003", "Daniel Brooks", "daniel.brooks@example.com", "94107"),
    ("C004", "Sofia Rossi", "sofia.rossi@example.com", "10001"),
    ("C005", "Kenji Tanaka", "kenji.tanaka@example.com", "98101"),
]

ORDERS = [  # id, customer, item, total, status, ordered_at, carrier, tracking, eta, last_scan
    ("1001", "C001", "Wireless Mouse", 29.99, "delivered", "2026-11-10", "UPS", "1Z999AA10000001", "2026-11-15", "Delivered, front porch"),
    ("1002", "C001", "Mechanical Keyboard", 119.00, "shipped", "2026-11-30", "FedEx", "7712000002", "2026-12-06", "In transit, Memphis TN"),
    ("1003", "C001", "USB-C Cable 2m", 12.99, "processing", "2026-12-03", None, None, "2026-12-09", None),
    ("1004", "C002", "Noise-Cancelling Headphones", 249.00, "delivered", "2026-10-28", "UPS", "1Z999AA10000004", "2026-11-02", "Delivered, handed to resident"),
    ("1005", "C002", "Phone Case", 19.99, "cancelled", "2026-11-05", None, None, None, None),
    ("1006", "C002", "Portable SSD 1TB", 89.99, "processing", "2026-12-03", None, None, "2026-12-10", None),
    ("1007", "C002", "Smartwatch", 199.00, "shipped", "2026-11-29", "UPS", "1Z999AA10000007", "2026-12-05", "Out for delivery, Chicago IL"),
    ("1008", "C003", "4K Monitor", 329.00, "delivered", "2026-11-01", "FedEx", "7712000008", "2026-11-06", "Delivered, mailroom"),
    ("1009", "C003", "Webcam 1080p", 59.99, "shipped", "2026-12-01", "USPS", "9400100000000000000009", "2026-12-07", "Arrived at USPS facility, Oakland CA"),
    ("1010", "C003", "Laptop Stand", 39.99, "processing", "2026-12-04", None, None, "2026-12-11", None),
    ("1011", "C004", "Bluetooth Speaker", 79.99, "delivered", "2026-11-12", "UPS", "1Z999AA10000011", "2026-11-17", "Delivered, front desk"),
    ("1012", "C004", "Wireless Earbuds", 129.00, "shipped", "2026-11-28", "FedEx", "7712000012", "2026-12-04", "Delayed: weather, Newark NJ"),
    ("1013", "C004", "HDMI Adapter", 14.99, "cancelled", "2026-11-20", None, None, None, None),
    ("1014", "C005", "Gaming Controller", 64.99, "delivered", "2026-11-18", "USPS", "9400100000000000000014", "2026-11-22", "Delivered, mailbox"),
    ("1015", "C005", "Smart Light Bulbs (4-pack)", 44.99, "processing", "2026-12-02", None, None, "2026-12-08", None),
]


def seed(db: Path) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    db.unlink(missing_ok=True)
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE customers (id TEXT PRIMARY KEY, name TEXT, email TEXT UNIQUE, zip TEXT);
        CREATE TABLE orders (
            id TEXT PRIMARY KEY, customer_id TEXT REFERENCES customers(id), item TEXT, total REAL,
            status TEXT CHECK (status IN ('processing','shipped','delivered','cancelled')),
            ordered_at TEXT, carrier TEXT, tracking_number TEXT, eta TEXT, last_scan TEXT);
    """)
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?)", CUSTOMERS)
    conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?)", ORDERS)
    conn.commit()
    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    seed(args.db)
    print(f"Seeded {len(CUSTOMERS)} customers and {len(ORDERS)} orders into {args.db}")
