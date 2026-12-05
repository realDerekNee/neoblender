# Cost estimate (no API calls made)

Plan: 4 models × 24 tasks × 2 tracks × 3 samples = 576 attempts, repair turn on, max_tokens 16000. Prices from `config/prices.json` (**unverified, TO VERIFY**, as of 2026-12-04).

## Token math

Measured with tiktoken `o200k_base` on the actual prompts and reference solutions, then scaled by an assumed provider-tokenizer factor (anthropic ×1.45, openai ×1.0, google ×1.1; TO VERIFY).

| track | system prompt | user prompt (mean) | reference solution (mean / median / sum over 24) |
|---|--:|--:|--:|
| hb | 1845 | 146.2 | 144.4 / 130.0 / 3465 |
| bpy | 435 | 149.2 | 369.5 / 371.0 / 8867 |

Per attempt: input = (system + user + 10) × factor; output = (reference tokens × code_mult + 60) × factor + reasoning tokens (capped at max_tokens). Repair turn (if on) for a fraction of attempts: input = first input + first reply + ~370 (repair prompt + error), output = first output.

| scenario | code_mult | reasoning tokens / call | repair rate |
|---|--:|--:|--:|
| low | 1.0 | 1000 | 10% |
| mid | 1.5 | 4000 | 25% |
| high | 2.5 | 12000 | 50% |
| hard cap | – | every call spends max_tokens | 100% |

Reasoning (thinking) tokens are billed as output by all three providers and dominate the cost; the hb system prompt is 4.2x the bpy one (it carries SKILL.md), while the hb reference solutions are 2.6x shorter.

## Estimate

### Frontier lineup

| model | track | attempts | calls (mid) | input tok (mid) | output tok (mid) | $ low | $ mid | $ high | $ hard cap |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| anthropic:claude-opus-5-5 | hb | 72 | 90.0 | 278,028 | 396,091 | 3.0 | 9.03 | 28.66 | 52.51 |
| anthropic:claude-opus-5-5 | bpy | 72 | 90.0 | 103,226 | 440,151 | 2.88 | 9.22 | 29.66 | 51.34 |
| anthropic:claude-fable-5-2 | hb | 72 | 90.0 | 278,028 | 396,091 | 5.99 | 18.07 | 57.31 | 105.03 |
| anthropic:claude-fable-5-2 | bpy | 72 | 90.0 | 103,226 | 440,151 | 5.75 | 18.43 | 59.31 | 102.68 |
| openai:gpt-6.2-astra | hb | 72 | 90.0 | 191,743 | 384,891 | 5.12 | 16.93 | 55.62 | 103.89 |
| openai:gpt-6.2-astra | bpy | 72 | 90.0 | 71,190 | 415,277 | 4.95 | 17.18 | 56.99 | 102.27 |
| google:gemini-4-carbon | hb | 72 | 90.0 | 210,917 | 387,380 | 2.66 | 8.59 | 28.0 | 52.07 |
| google:gemini-4-carbon | bpy | 72 | 90.0 | 78,309 | 420,805 | 2.56 | 8.73 | 28.75 | 51.18 |

| model | $ low | $ mid | $ high | $ hard cap |
|---|--:|--:|--:|--:|
| anthropic:claude-opus-5-5 | 5.88 | 18.25 | 58.32 | 103.85 |
| anthropic:claude-fable-5-2 | 11.74 | 36.50 | 116.62 | 207.71 |
| openai:gpt-6.2-astra | 10.07 | 34.11 | 112.61 | 206.16 |
| google:gemini-4-carbon | 5.22 | 17.32 | 56.75 | 103.25 |
| **total** | **32.91** | **106.18** | **344.30** | **620.97** |

### Mid-tier lineup (for comparison)

| model | track | attempts | calls (mid) | input tok (mid) | output tok (mid) | $ low | $ mid | $ high | $ hard cap |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| anthropic:claude-sonnet-5-5 | hb | 72 | 90.0 | 278,028 | 396,091 | 1.5 | 4.52 | 14.33 | 26.26 |
| anthropic:claude-sonnet-5-5 | bpy | 72 | 90.0 | 103,226 | 440,151 | 1.44 | 4.61 | 14.83 | 25.67 |
| openai:gpt-6.2-sol | hb | 72 | 90.0 | 191,743 | 384,891 | 1.28 | 4.23 | 13.9 | 25.97 |
| openai:gpt-6.2-sol | bpy | 72 | 90.0 | 71,190 | 415,277 | 1.24 | 4.3 | 14.25 | 25.57 |
| google:gemini-4-neon | hb | 72 | 90.0 | 210,917 | 387,380 | 1.99 | 6.44 | 21.0 | 39.05 |
| google:gemini-4-neon | bpy | 72 | 90.0 | 78,309 | 420,805 | 1.92 | 6.55 | 21.57 | 38.39 |

| model | $ low | $ mid | $ high | $ hard cap |
|---|--:|--:|--:|--:|
| anthropic:claude-sonnet-5-5 | 2.94 | 9.13 | 29.16 | 51.93 |
| openai:gpt-6.2-sol | 2.52 | 8.53 | 28.15 | 51.54 |
| google:gemini-4-neon | 3.91 | 12.99 | 42.57 | 77.44 |
| **total** | **9.37** | **30.65** | **99.88** | **180.91** |

The runner refuses paid models without `--approve-spend USD`, refuses when the mid estimate exceeds it, and stops issuing calls once actual spend (from API usage × price table) reaches it.
