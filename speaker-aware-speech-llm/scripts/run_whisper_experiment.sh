#!/usr/bin/env bash
# Run from speaker-aware-speech-llm. Requires CUDA and internet for public downloads.
set -euo pipefail
DATA=${1:?data root required}
OUT=${2:?output root required}
if [[ -e "$OUT" ]]; then echo "Use a new output root: $OUT" >&2; exit 1; fi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA required"'
mkdir -p "$OUT"
# Download only training before the training run. Do not use test rows to tune.
bash scripts/prepare_data.sh "$DATA" libri_train100
python scripts/train_whisper_lora.py --data_root "$DATA" --out "$OUT/training" --train_count 4000 --dev_count 256 --epochs 1 2>&1 | tee "$OUT/train.log"
bash scripts/prepare_data.sh "$DATA" libri_test
python - "$DATA" "$OUT" <<'PY'
import sys,json
from pathlib import Path
root,out=map(Path,sys.argv[1:])
ids=json.loads((out/"training/split_ids.json").read_text())
speakers={x.split("-")[0] for x in ids["train"]+ids["dev"]}
test={p.parent.parent.name for p in (root/"LibriSpeech/test-clean").rglob("*.trans.txt")}
assert test and not speakers&test,"train/dev and test speaker overlap"
assert len(list((root/"LibriSpeech/test-clean").rglob("*.flac")))==2620,"Incomplete official test-clean"
assert json.loads((out/"training/training_report.json").read_text())["completed"]
print("Official test speakers are disjoint:",len(test))
PY
python scripts/eval_whisper_adapter.py --data_root "$DATA" --adapter "$OUT/training/adapter" --model openai/whisper-base --split test-clean --out "$OUT/evaluation" --batch 8 --device cuda 2>&1 | tee "$OUT/eval.log"
python - "$OUT" <<'PY'
import json,sys,hashlib
from pathlib import Path
out=Path(sys.argv[1]); train=out/"training/training_report.json"; evaluation=out/"evaluation/paired_wer.json"
t=json.loads(train.read_text()); e=json.loads(evaluation.read_text())
assert t["completed"] and e["n_utts"]+e["dropped_over_30s"]==2620
result={"status":"completed","training":t,"paired_evaluation":e,
        "results_sha256":{str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [train,evaluation,out/"evaluation/baseline.jsonl",out/"evaluation/adapter.jsonl"]}}
(out/"experiment_report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
print(json.dumps(result,indent=2))
PY
