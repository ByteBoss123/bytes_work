"""Shared paths and the intimates/loungewear query taxonomy."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "data_raw"
ESCI_EXAMPLES = RAW / "esci" / "shopping_queries_dataset_examples.parquet"
ESCI_PRODUCTS = RAW / "esci" / "shopping_queries_dataset_products.parquet"
RTR_JSON = RAW / "rtr" / "rtr.json.gz"
DATA = ROOT / "data"
OUT = ROOT / "outputs"

# Query terms that define the intimates / sleep / lounge category.
# Matched on whole words in the shopper's query text (case-insensitive).
INTIMATES_TERMS = [
    "bra", "bras", "bralette", "bralettes", "lingerie", "panty", "panties",
    "underwear", "thong", "thongs", "boyshort", "boyshorts", "hipster",
    "hipsters", "brief", "briefs", "boxer", "boxers", "bodysuit", "bodysuits",
    "corset", "corsets", "bustier", "teddy", "babydoll", "chemise", "garter",
    "garters", "negligee", "camisole", "cami", "nightgown", "nightgowns",
    "nightie", "sleepwear", "pajama", "pajamas", "pyjamas", "pj", "pjs",
    "robe", "robes", "loungewear", "slip dress", "wireless bra", "strapless bra", "plunge bra", "shapewear", "push-up", "pushup", "underwire", "balconette",
    "nursing bra", "sports bra", "intimates",
]

ESCI_GAIN = {"E": 3, "S": 2, "C": 1, "I": 0}  # graded relevance used by the ESCI paper
