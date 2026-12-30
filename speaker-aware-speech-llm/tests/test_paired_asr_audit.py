import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from paired_asr_audit import compare,edits

def row(uid,ref,hyp):
    return {"id":uid,"ref":ref,"hyp":hyp}

class Tests(unittest.TestCase):
    def test_deletions(self): self.assertEqual(edits("a b",""),(2,0,2,0))
    def test_insertions(self): self.assertEqual(edits("a","a b"),(1,0,0,1))
    def test_substitution(self): self.assertEqual(edits("a b","a c"),(2,1,0,0))
    def test_corpus_weighted(self):
        a={"1":row("1","one",""),"2":row("2","one two three","one two three")}
        b={"1":row("1","one","one"),"2":a["2"]}
        r=compare(a,b,draws=10)
        self.assertEqual(r["baseline"]["wer"],.25); self.assertEqual(r["candidate"]["wer"],0)
        self.assertEqual(r["relative_wer_reduction"],1)
    def test_mismatch(self):
        a={"1":row("1","a","a")}
        with self.assertRaises(ValueError): compare(a,{"2":row("2","a","a")})
        with self.assertRaises(ValueError): compare(a,{"1":row("1","b","a")})
    def test_speaker_group(self):
        a={k:row(k,"one","one") for k in ["1-0-0","1-1-0","2-0-0"]}
        self.assertEqual(compare(a,a,group="librispeech-speaker",draws=10)["groups"],2)
if __name__=="__main__": unittest.main()
