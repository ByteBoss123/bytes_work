"""Compare two saved ASR hypothesis files on an identical held-out manifest.
No model is downloaded unless the Whisper normalizer is explicitly selected.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np


def read_jsonl(path):
    rows={}
    for line in Path(path).read_text().splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        if any(not isinstance(r.get(k),str) for k in ("id","ref","hyp")):
            raise ValueError("Each record needs string id, ref and hyp")
        if not r["id"] or r["id"] in rows:
            raise ValueError("Empty or duplicated recording id: "+r["id"])
        rows[r["id"]]=r
    if not rows: raise ValueError("Empty hypothesis file")
    return rows


def basic(text):
    return " ".join(re.sub(r"[^a-z0-9' ]+"," ",text.lower().replace("-"," ")).split())


def edits(ref,hyp):
    """Levenshtein alignment; deterministic substitution/deletion/insertion tie order."""
    a,b=ref.split(),hyp.split()
    prev=[(j,0,0,j) for j in range(len(b)+1)]
    for i,x in enumerate(a,1):
        cur=[(i,0,i,0)]
        for j,y in enumerate(b,1):
            diag=prev[j-1]
            if x==y:
                cur.append(diag)
            else:
                sub=(diag[0]+1,diag[1]+1,diag[2],diag[3])
                d=prev[j]; delete=(d[0]+1,d[1],d[2]+1,d[3])
                k=cur[-1]; insert=(k[0]+1,k[1],k[2],k[3]+1)
                cur.append(min((sub,delete,insert),key=lambda q:q[0]))
        prev=cur
    return len(a),*prev[-1][1:]


def compare(base,cand,norm=basic,group="recording",draws=2000,seed=0):
    if set(base)!=set(cand):
        raise ValueError(f"Mismatched IDs: baseline-only={len(set(base)-set(cand))}; candidate-only={len(set(cand)-set(base))}")
    if draws<1: raise ValueError("draws must be positive")
    rows=[]; dropped=0
    for uid in sorted(base):
        a,b=base[uid],cand[uid]
        if a["ref"]!=b["ref"]: raise ValueError("Reference mismatch: "+uid)
        ref=norm(a["ref"])
        if not ref: dropped+=1; continue
        # Do not replace an empty hypothesis with a fake token: it is all deletions.
        g=uid
        if group=="librispeech-speaker":
            if not re.fullmatch(r"\d+-\d+-\d+",uid): raise ValueError("Not a LibriSpeech utterance ID: "+uid)
            g=uid.split("-")[0]
        elif group=="slurp-utterance":
            if a.get("slurp_id") is None or str(a["slurp_id"])!=str(b.get("slurp_id")):
                raise ValueError("Matching slurp_id required for grouping")
            g=str(a["slurp_id"])
        x=edits(ref,norm(a["hyp"])); y=edits(ref,norm(b["hyp"]))
        rows.append((g,x,y))
    if not rows: raise ValueError("No nonempty references")
    G={}
    for g,x,y in rows: G[g]=G.get(g,np.zeros(7,dtype=int))+np.array([x[0],*x[1:],*y[1:]])
    v=np.array(list(G.values()))
    def summarize(s):
        word=int(s[0]); b=int(s[1:4].sum()); c=int(s[4:].sum())
        return {"reference_words":word,"baseline":{"wer":b/word,"substitutions":int(s[1]),"deletions":int(s[2]),"insertions":int(s[3])},
                "candidate":{"wer":c/word,"substitutions":int(s[4]),"deletions":int(s[5]),"insertions":int(s[6])},
                "absolute_wer_reduction":(b-c)/word,"relative_wer_reduction":(b-c)/b if b else None}
    res=summarize(v.sum(0))
    rng=np.random.default_rng(seed)
    diffs=[]
    for _ in range(draws):
        s=v[rng.integers(len(v),size=len(v))].sum(0)
        diffs.append((s[1:4].sum()-s[4:].sum())/s[0])
    res.update({"n_utts":len(rows),"dropped_empty_reference":dropped,"groups":len(G),"grouping":group,
                "absolute_wer_reduction_ci95":np.percentile(diffs,[2.5,97.5]).tolist(),
                "improved_utts":sum(sum(y[1:])<sum(x[1:]) for _,x,y in rows),
                "worsened_utts":sum(sum(y[1:])>sum(x[1:]) for _,x,y in rows),
                "bootstrap_draws":draws,"seed":seed})
    return res


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline",type=Path,required=True); ap.add_argument("--candidate",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--normalizer",choices=("whisper","basic"),default="whisper")
    ap.add_argument("--whisper",default="openai/whisper-base")
    ap.add_argument("--group",choices=("recording","librispeech-speaker","slurp-utterance"),required=True)
    ap.add_argument("--baseline-condition",choices=("headset","farfield"))
    ap.add_argument("--draws",type=int,default=2000)
    args=ap.parse_args()
    a,b=read_jsonl(args.baseline),read_jsonl(args.candidate)
    if args.baseline_condition:
        if any(not isinstance(r.get("farfield"),bool) for r in a.values()): raise ValueError("Expected boolean farfield")
        a={k:r for k,r in a.items() if r["farfield"]==(args.baseline_condition=="farfield")}
    norm=basic
    if args.normalizer=="whisper":
        from transformers import WhisperTokenizer
        norm=WhisperTokenizer.from_pretrained(args.whisper).normalize
    res=compare(a,b,norm,args.group,args.draws)
    res.update({"normalizer":args.normalizer,"whisper_normalizer_model":args.whisper if args.normalizer=="whisper" else None,
                "baseline_sha256":hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                "candidate_sha256":hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
                "baseline_condition":args.baseline_condition})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
    print(json.dumps(res,indent=2))
if __name__=="__main__": main()
