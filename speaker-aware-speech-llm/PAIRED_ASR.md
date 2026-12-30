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

## Fresh training if the original adapter is unavailable

The new [GPU notebook](notebooks/06_whisper_lora_train_eval.ipynb) runs an independent
Whisper-base LoRA experiment from scratch on public LibriSpeech audio. Select an
available CUDA GPU and enable internet, then Run All. No paid resources are required
if the free Kaggle quota is available.

- 4,000 training utterances, 256 development utterances, with disjoint speaker IDs;
  deterministic selection (seed 42) from the full official train-clean-100 split.
- One fixed training epoch, rank 16, attention query/value LoRA, batch 4 and
  accumulation 4. Dev loss selects the saved adapter; no official test examples
  are loaded until training finishes.
- Official test-clean completeness and speaker disjointness are checked, and
  both systems decode the same eligible test recordings.
- Training logs, adapter, split manifests, both hypotheses and aggregate WER
  are saved under the experiment output directory with data fingerprints.
- Five new CPU tests validate the split and fingerprint logic. The CUDA training
  and inference path has **not yet been executed** in the current workspace.

```sh
bash scripts/run_whisper_experiment.sh /tmp/librispeech /tmp/new_whisper_experiment
```

The new result may differ from any earlier Whisper experiment. Do not claim a
performance gain if the paired test does not demonstrate one.
