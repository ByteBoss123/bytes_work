# Paired ASR evaluation

Compare identical recording IDs and verbatim references before scoring. The pipeline
reports corpus-weighted WER, substitutions, deletions, insertions, improved/worsened
utterances and a paired bootstrap interval for absolute WER reduction. LibriSpeech
uses speaker-cluster bootstrap; SLURP can use utterance ID (multiple microphones/takes
may be correlated, and this is not a speaker-disjoint evaluation). Empty hypotheses
are scored as deletions; empty normalized references are counted and excluded.

## Evaluate a real Whisper LoRA adapter (Kaggle GPU or CPU)

Use an adapter trained **without seeing the test split** and the same original base
checkpoint. This is distinct from the Whisper-encoder/Qwen speech LLM in this repo.

```sh
python scripts/eval_whisper_adapter.py --data_root /tmp/data --model openai/whisper-base \
  --adapter /path/to/actual/whisper-lora --split test-clean --out results/whisper_adapter
```

This evaluates all eligible (<=30s) utterances, writes both hypotheses and the paired
report, and fails if the adapter's declared base model is different. For a CPU run
add `--device cpu`. Do not report a WER until real inference has completed.

## Compare the speech LLM and Whisper-small baseline

Run the existing `scripts/asr_whisper.py` and `scripts/sllm_eval.py` on the full
LibriSpeech test-clean sets. Then:

```sh
python scripts/paired_asr_audit.py \
  --baseline results/asr/hyp_librispeech_test_clean.jsonl \
  --candidate results/sllm/pred_librispeech_test_clean.jsonl \
  --whisper openai/whisper-small --group librispeech-speaker \
  --out results/sllm/paired_librispeech.json
```

For SLURP, the updated speech-LLM evaluator also saves ASR hypotheses by microphone
condition. Compare the baseline `hyp_slurp_test.jsonl` against
`pred_slurp_test_headset_asr.jsonl` with `--baseline-condition headset --group slurp-utterance`;
repeat for farfield. The exact ID-set check intentionally fails for different
sampling or filtering; do not silently intersect a test set.

```sh
python -m unittest discover -s tests -p test_paired_asr_audit.py
```

Six unit tests check scorer logic; synthetic fixtures are **not** model evaluation
evidence. No new WER claim is made: the repository does not currently contain the
trained Whisper-base adapter or its held-out hypotheses. The real inference path
needs a compatible adapter and accessible audio/models.
