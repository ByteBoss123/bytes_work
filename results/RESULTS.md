# Measured results

Runs from 13 November 2026 on AWS SageMaker. Machine-readable copy: [`speech_llm_results.json`](speech_llm_results.json).

## Transcription: word error rate (lower is better)

| Test set | Recordings | Whisper-small, not fine-tuned | Speech LLM, 0.5B | Speech LLM, 3B |
|---|---|---|---|---|
| SLURP, far-field microphone | 6,797 | 28.9% | 24.4% | **22.2%** |
| SLURP, headset | 6,281 | 15.7% | 14.9% | **13.3%** |
| LibriSpeech test-clean (read speech) | 2,611 | **3.3%** | 8.4% | 5.6% |

The speech LLM is better on voice-assistant commands and worse on clean read speech.

## Understanding commands directly from audio (3B, official SLURP metric)

| Microphone | Intent F1 | Entity F1 | SLU-F1 |
|---|---|---|---|
| Headset | 0.834 | 0.599 | 0.685 |
| Far-field | 0.784 | 0.525 | 0.624 |

## Setup

- 3B run: frozen Whisper-small encoder, trained projector, Qwen2.5-3B-Instruct with LoRA (rank 16); 40.4M trainable parameters.
- 79,167 training examples: 48,654 for transcription and 30,513 for understanding. 6,000 steps, 88.6 minutes on 4 NVIDIA L40S GPUs.
- Whisper's English text normalizer is applied to every reference and output. Both systems are scored on the same recordings.

## What these numbers do not show

- **The baseline was not fine-tuned.** Whisper-small never saw SLURP, while the speech LLM trained on it. The gain combines adapting to the domain with adding the LLM, and this comparison cannot separate the two. A Whisper-small model fine-tuned on SLURP is the missing baseline.
- **Speakers overlap.** In the official SLURP split, 136 of 142 test speakers also appear in training, so this is not a test on new speakers.
- **One seed, no confidence intervals.** The 3B run's SLURP transcripts were not saved, so a paired interval cannot be calculated without rerunning the evaluation.
- **The 0.5B and 3B runs differ in more than size.** The 3B model also trained for more steps on more LibriSpeech data.
