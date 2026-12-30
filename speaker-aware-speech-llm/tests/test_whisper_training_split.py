import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from train_whisper_lora import split_items,fingerprint
def rows():
    return [{"id":f"{s}-1-{i}","text":f"sample {s} {i}"} for s in range(10) for i in range(5)]
class Tests(unittest.TestCase):
    def test_disjoint(self):
        a,b=split_items(rows(),20,4)
        self.assertEqual((len(a),len(b)),(20,4))
        self.assertFalse({r["id"].split("-")[0] for r in a}&{r["id"].split("-")[0] for r in b})
    def test_reproducible(self):
        self.assertEqual(split_items(rows(),20,4),split_items(rows(),20,4))
    def test_duplicate(self):
        r=rows()
        with self.assertRaises(ValueError): split_items(r+[r[0]],20,4)
    def test_size(self):
        with self.assertRaises(ValueError): split_items(rows(),99,4)
    def test_fingerprint_order_independent(self):
        self.assertEqual(fingerprint(rows()),fingerprint(list(reversed(rows()))))
if __name__=="__main__": unittest.main()
