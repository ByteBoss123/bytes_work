"""Build the two working datasets from the raw public sources.

1. ESCI intimates subset: US-locale Amazon shopping queries whose text names an
   intimates / sleep / lounge product, with every human-judged (query, product)
   pair and the product text. Official ESCI train/test split is kept.
2. Rent the Runway orders: one row per rental with fit feedback and the
   renter's self-reported size profile, cleaned and typed.
"""
import gzip
import hashlib
import json
import re

import duckdb
import numpy as np
import pandas as pd

from config import (DATA, ESCI_EXAMPLES, ESCI_GAIN, ESCI_PRODUCTS,
                    INTIMATES_TERMS, RTR_JSON)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_esci():
    pat = r"\b(" + "|".join(re.escape(t) for t in INTIMATES_TERMS) + r")\b"
    con = duckdb.connect()
    judged = con.sql(f"""
        select e.query_id, e.query, e.product_id, e.esci_label, e.split,
               p.product_title, p.product_brand, p.product_color,
               p.product_bullet_point, p.product_description
        from '{ESCI_EXAMPLES}' e
        join '{ESCI_PRODUCTS}' p
          on e.product_id = p.product_id and e.product_locale = p.product_locale
        where e.product_locale = 'us'
          and regexp_matches(lower(e.query), '{pat}')
    """).df()
    judged["gain"] = judged["esci_label"].map(ESCI_GAIN)
    for c in ["product_title", "product_brand", "product_color",
              "product_bullet_point", "product_description"]:
        judged[c] = judged[c].fillna("")
    judged.to_parquet(DATA / "esci_intimates_judged.parquet", index=False)

    catalog = (judged.drop_duplicates("product_id")
               [["product_id", "product_title", "product_brand", "product_color",
                 "product_bullet_point", "product_description"]])
    catalog.to_parquet(DATA / "esci_intimates_catalog.parquet", index=False)
    return judged, catalog


def _height_in(h):
    if not isinstance(h, str):
        return np.nan
    m = re.match(r"(\d+)' (\d+)\"", h)
    return int(m.group(1)) * 12 + int(m.group(2)) if m else np.nan


def _bust(b):
    if not isinstance(b, str):
        return (np.nan, None)
    m = re.match(r"(\d+)([a-z+/]+)", b.lower())
    return (int(m.group(1)), m.group(2)) if m else (np.nan, None)


def build_rtr():
    rows = [json.loads(line) for line in gzip.open(RTR_JSON, "rt")]
    df = pd.DataFrame(rows)
    df = df.rename(columns={"bust size": "bust_size", "body type": "body_type",
                            "rented for": "rented_for"})
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["weight_lbs"] = pd.to_numeric(df["weight"].str.replace("lbs", ""), errors="coerce")
    df["height_in"] = df["height"].map(_height_in)
    bust = df["bust_size"].map(_bust)
    df["band"] = bust.map(lambda x: x[0])
    df["cup"] = bust.map(lambda x: x[1])
    df["review_date"] = pd.to_datetime(df["review_date"], format="%B %d, %Y")
    keep = ["user_id", "item_id", "review_date", "fit", "size", "category",
            "rented_for", "rating", "bust_size", "band", "cup", "body_type",
            "height_in", "weight_lbs", "age"]
    df = df[keep].copy()
    # Ages outside 15-90 are data-entry noise in the public release.
    df.loc[(df["age"] < 15) | (df["age"] > 90), "age"] = np.nan
    df.to_parquet(DATA / "rtr_orders.parquet", index=False)
    return df


def main():
    DATA.mkdir(exist_ok=True)
    judged, catalog = build_esci()
    rtr = build_rtr()
    manifest = {
        "sources": {
            "esci_examples": {"file": ESCI_EXAMPLES.name, "sha256": sha256(ESCI_EXAMPLES),
                              "origin": "github.com/amazon-science/esci-data"},
            "esci_products": {"file": ESCI_PRODUCTS.name, "sha256": sha256(ESCI_PRODUCTS),
                              "origin": "github.com/amazon-science/esci-data"},
            "rent_the_runway": {"file": RTR_JSON.name, "sha256": sha256(RTR_JSON),
                                "origin": "Misra et al. RecSys 2018 public release "
                                          "(GitHub mirror a-markova/renttherunway)"},
        },
        "esci_intimates": {
            "judged_pairs": int(len(judged)),
            "queries": int(judged["query_id"].nunique()),
            "queries_by_split": judged.groupby("split")["query_id"].nunique().to_dict(),
            "catalog_products": int(len(catalog)),
            "label_counts": judged["esci_label"].value_counts().to_dict(),
        },
        "rtr": {
            "orders": int(len(rtr)), "users": int(rtr["user_id"].nunique()),
            "items": int(rtr["item_id"].nunique()),
            "date_min": str(rtr["review_date"].min().date()),
            "date_max": str(rtr["review_date"].max().date()),
            "fit_share": rtr["fit"].value_counts(normalize=True).round(4).to_dict(),
            "bust_size_present": float(rtr["bust_size"].notna().mean().round(4)),
        },
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
