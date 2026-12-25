"""Segment Spec (V2 E-commerce) tracking plan + replay of real data as events.

Writes:
  segment/tracking_plan.json   JSON Schemas for the events the search and
                               recommendation systems need (Protocols-style)
  segment/events_sample.jsonl  real ESCI searches and real Rent the Runway
                               orders, shaped as Segment identify/track calls
  data/segment_warehouse.duckdb  the per-event tables Segment's warehouse
                               connector would create (identifies,
                               products_searched, order_completed), rebuilt from
                               the replayed events, plus a check that the
                               recommender's training table can be rebuilt
                               from them exactly.

No live Segment workspace is used: events are validated against the plan
locally. Sending them is one call per event with analytics-python and a
write key.
"""
import hashlib
import json

import duckdb
import jsonschema
import pandas as pd

from config import DATA, ROOT

SEG = ROOT / "segment"

PLAN = {
    "identify": {
        "type": "object", "required": ["type", "userId", "traits", "timestamp"],
        "properties": {
            "type": {"const": "identify"}, "userId": {"type": "string"},
            "timestamp": {"type": "string", "format": "date-time"},
            "traits": {"type": "object", "additionalProperties": False, "properties": {
                "bust_size": {"type": ["string", "null"]},
                "body_type": {"type": ["string", "null"]},
                "height_in": {"type": ["number", "null"]},
                "weight_lbs": {"type": ["number", "null"]},
                "age": {"type": ["number", "null"]}}}}},
    "Products Searched": {
        "type": "object", "required": ["type", "event", "anonymousId", "properties", "timestamp"],
        "properties": {
            "type": {"const": "track"}, "event": {"const": "Products Searched"},
            "anonymousId": {"type": "string"},
            "timestamp": {"type": "string"},
            "properties": {"type": "object", "required": ["query"],
                           "properties": {"query": {"type": "string", "minLength": 1}}}}},
    "Product List Viewed": {
        "type": "object", "required": ["type", "event", "properties"],
        "properties": {
            "type": {"const": "track"}, "event": {"const": "Product List Viewed"},
            "properties": {"type": "object", "required": ["list_id", "products"], "properties": {
                "list_id": {"type": "string"}, "category": {"type": "string"},
                "products": {"type": "array", "items": {"type": "object",
                             "required": ["product_id", "position"], "properties": {
                                 "product_id": {"type": "string"},
                                 "position": {"type": "integer", "minimum": 1}}}}}}}},
    "Order Completed": {
        "type": "object", "required": ["type", "event", "userId", "properties", "timestamp"],
        "properties": {
            "type": {"const": "track"}, "event": {"const": "Order Completed"},
            "userId": {"type": "string"}, "timestamp": {"type": "string"},
            "properties": {"type": "object", "required": ["order_id", "products"], "properties": {
                "order_id": {"type": "string"},
                "products": {"type": "array", "minItems": 1, "items": {
                    "type": "object", "required": ["product_id", "category", "size"],
                    "properties": {"product_id": {"type": "string"}, "category": {"type": "string"},
                                   "size": {"type": "number"},
                                   "fit_feedback": {"enum": ["small", "fit", "large"]}}}}}}}},
}


def _none(v):
    return None if pd.isna(v) else (float(v) if isinstance(v, (int, float)) else v)


def build_events():
    rtr = pd.read_parquet(DATA / "rtr_orders.parquet")
    esci = pd.read_parquet(DATA / "esci_intimates_judged.parquet")
    events = []
    for r in rtr.itertuples():
        ts = r.review_date.strftime("%Y-%m-%dT00:00:00Z")
        oid = hashlib.md5(f"{r.user_id}-{r.item_id}-{ts}".encode()).hexdigest()[:16]
        events.append({"type": "identify", "userId": r.user_id, "timestamp": ts,
                       "traits": {"bust_size": _none(r.bust_size), "body_type": _none(r.body_type),
                                  "height_in": _none(r.height_in), "weight_lbs": _none(r.weight_lbs),
                                  "age": _none(r.age)}})
        events.append({"type": "track", "event": "Order Completed", "userId": r.user_id,
                       "timestamp": ts, "properties": {"order_id": oid, "products": [{
                           "product_id": r.item_id, "category": r.category or "unknown",
                           "size": float(r.size), "fit_feedback": r.fit}]}})
    # ESCI queries carry no timestamp or shopper id; the anonymousId is the query id.
    for qid, g in esci.groupby("query_id"):
        events.append({"type": "track", "event": "Products Searched", "anonymousId": f"q{qid}",
                       "timestamp": "1970-01-01T00:00:00Z", "properties": {"query": g["query"].iloc[0]}})
    return events


def validate(events):
    validators = {k: jsonschema.Draft202012Validator(v) for k, v in PLAN.items()}
    errors = 0
    for e in events:
        v = validators["identify" if e["type"] == "identify" else e["event"]]
        if not v.is_valid(e):
            errors += 1
    return errors


def to_warehouse(events):
    """Flatten events the way Segment's warehouse loader does: one table per event."""
    con = duckdb.connect(str(DATA / "segment_warehouse.duckdb"))
    ident = pd.DataFrame([{"user_id": e["userId"], "timestamp": e["timestamp"], **e["traits"]}
                          for e in events if e["type"] == "identify"])
    orders = pd.DataFrame([{"user_id": e["userId"], "timestamp": e["timestamp"],
                            "order_id": e["properties"]["order_id"], **p}
                           for e in events if e.get("event") == "Order Completed"
                           for p in e["properties"]["products"]])
    searched = pd.DataFrame([{"anonymous_id": e["anonymousId"], "query": e["properties"]["query"]}
                             for e in events if e.get("event") == "Products Searched"])
    for name, df in [("identifies", ident), ("order_completed", orders), ("products_searched", searched)]:
        con.register("tmp", df)
        con.sql(f"create or replace table {name} as select * from tmp")
        con.unregister("tmp")
    # Rebuild the recommender's training table from warehouse tables and compare.
    rebuilt = con.sql("""
        select o.user_id, o.product_id as item_id, o.fit_feedback as fit, o.size,
               cast(o.timestamp as date) as review_date
        from order_completed o order by all""").df()
    con.close()
    src = pd.read_parquet(DATA / "rtr_orders.parquet")[["user_id", "item_id", "fit", "size", "review_date"]]
    src = src.assign(review_date=src.review_date.dt.date, size=src["size"].astype(float))
    rebuilt = rebuilt.assign(review_date=pd.to_datetime(rebuilt.review_date).dt.date)
    key = ["user_id", "item_id", "fit", "size", "review_date"]
    a = src.sort_values(key).reset_index(drop=True)
    b = rebuilt[key].sort_values(key).reset_index(drop=True)
    return {"identifies": len(ident), "order_completed_rows": len(orders),
            "products_searched": len(searched), "rebuild_matches_source": bool(a.equals(b))}


def main():
    SEG.mkdir(exist_ok=True)
    (SEG / "tracking_plan.json").write_text(json.dumps(PLAN, indent=2))
    events = build_events()
    errs = validate(events)
    with open(SEG / "events_sample.jsonl", "w") as f:
        for e in events[:200] + [e for e in events if e.get("event") == "Products Searched"][:50]:
            f.write(json.dumps(e) + "\n")
    wh = to_warehouse(events)
    out = {"events": len(events), "schema_violations": errs, **wh}
    (ROOT / "outputs" / "segment_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
