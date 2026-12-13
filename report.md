---
title: Homework 4 -- Ukrainian 5th-grade math with small language models
author: Viktoriya Kibyeryeva
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Introduction

The task (Kaggle `ukrainian-school-math-slm-hw4-ucu-ai-2026`) is to answer short Ukrainian 5th-grade math problems from 29 skills; the metric is exact match of a normalised answer. I split `train.csv` (1,526 rows) once, stratified by skill (80/20, seed 42): a 1,220-row pool (source of few-shot examples and fine-tuning data) and a 306-row validation set with all 29 skills. Every number below is measured on that same validation set.

Models: Gemma-3-4B-it and MamayLM-Gemma-3-4B-IT-v1.0. 
With $n=306$ the standard error is $\sqrt{p(1-p)/n}\approx 2.4$ points at $p=0.8$, so 1–3 point gaps are noise.

## Method

**Prompting.** Three strategies, all with Ukrainian instructions and a fixed answer format: (a) *zero-shot CoT*, ending with `Відповідь: <число>`; (b) *skill-matched 3-shot CoT*: three pool examples of the same skill, with the `steps` column as the worked solution; (c) *Python tool use*: the model writes a short program (`Fraction`, `gcd`, `lcm`), I execute it in a sandbox and read the variable `answer`.

**Fine-tuning: rejection-sampling SFT on verified programs.** The teacher is Gemma-3-4B-it (4-bit) given privileged hints (the problem plus the dataset's `steps` and `hints`). For each pool problem it sampled 2 programs ($T=0.7$); I executed them and kept the shortest whose result equals the gold answer: 1,117 of 1,220 problems (91.6%) got a verified solution. Training pairs use the student prompt *without* hints. The student is Gemma-3-4B-it with QLoRA (Unsloth): $r=16$, $\alpha=32$ on attention and MLP of the language tower, 3 epochs, lr $2\cdot10^{-4}$ (cosine), effective batch 16. The loss is next-token cross-entropy on the response tokens only:

$$
\mathcal{L}(\theta) = -\frac{1}{|R|}\sum_{t \in R} \log p_\theta(y_t \mid x, y_{<t})
$$

**Final model.** LoRA adapter [`vi-kibereva/gemma3-4b-kmit-math5-lora`](https://huggingface.co/vi-kibereva/gemma3-4b-kmit-math5-lora) on `google/gemma-3-4b-it`. To run it: load the base model, attach the adapter, build the tool-use prompt (`SYSTEM_PROMPT_POT`, then `Тема: …`, `Задача: …`) with the chat template, decode greedily (≤128 tokens), execute the code block and format `answer`.

```python
from peft import PeftModel; from transformers import AutoModelForCausalLM, AutoTokenizer
repo = "vi-kibereva/gemma3-4b-kmit-math5-lora"
tok = AutoTokenizer.from_pretrained(repo); tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained("google/gemma-3-4b-it", device_map="auto", torch_dtype="bfloat16")
m = PeftModel.from_pretrained(m, repo).eval()
```

## Results

| Strategy (accuracy, $n=306$)           | Gemma-3-4B | MamayLM-4B     |
|----------------------------------------|-----------:|---------------:|
| Zero-shot CoT                          | 72.2%      | 71.2%          |
| Skill-matched 3-shot CoT               | 78.1%      | 76.1%          |
| Python tool use (best prompting)       | 79.4%      | 73.2%          |
| **LoRA SFT, tool use (greedy)**        | **90.9%**  | not fine-tuned |

Few-shot adds 5–6 points over zero-shot. Tool use is best for Gemma (+7) but worse than few-shot for MamayLM, so the Ukrainian-specialised model is not better here. Fine-tuning beats the best prompting run by **+11.4 points** (278/306 vs 243/306) with the same prompt and extractor. A later output formatter (numerator/denominator questions, decimal vs fraction) raises it to 95.4% (292/306), but its rules were written after reading validation errors, so 90.9% is the clean number.

**Accuracy per skill** (best prompting run, Gemma tool use, vs. the fine-tuned model, both with the same raw extractor, %). Twelve skills are at 100% for both (AVG, N-DIVREM, N-ADD-MULTI, G-VOL, G-PERIM, N-ORDER, N-GCD, N-LCM, N-SUB-MULTI, N-POWER, N-MUL-MULTI, WORD-1); the other 17:

| Skill       | n  | Tool use | SFT   | Skill      | n  | Tool use | SFT   |
|-------------|---:|---------:|------:|------------|---:|---------:|------:|
| D-ADD       | 11 | 0.0      | 100.0 | WORD-2     | 12 | 83.3     | 100.0 |
| G-AREA      | 3  | 0.0      | 100.0 | EQ-ADD-SUB | 12 | 83.3     | 100.0 |
| D-SUB       | 12 | 16.7     | 100.0 | D-MUL10    | 12 | 83.3     | 75.0  |
| F-REDUCE    | 11 | 18.2     | 0.0   | U-LEN      | 11 | 90.9     | 100.0 |
| N-ROUND     | 12 | 41.7     | 91.7  | N-DIVTEST  | 12 | 91.7     | 100.0 |
| F-MIXED     | 7  | 42.9     | 57.1  | EQ-MUL     | 11 | 100.0    | 63.6  |
| U-MASS      | 11 | 63.6     | 72.7  | MOTION     | 12 | 100.0    | 83.3  |
| N-DIV-MULTI | 12 | 66.7     | 100.0 | U-TIME     | 10 | 100.0    | 90.0  |
| P-PCT       | 12 | 75.0     | 100.0 |            |    |          |       |

Prompting fails mainly on decimal arithmetic (D-ADD 0%, D-SUB 16.7%), fraction skills (F-REDUCE, F-MIXED) and rounding (N-ROUND 41.7%). The decimal failures are probably a format problem (`Fraction` prints as `p/q`, gold is a decimal). SFT fixes these (+50 to +100 points) but regresses on F-REDUCE (0%), EQ-MUL, MOTION and D-MUL10. F-REDUCE accounts for 11 of the 28 raw SFT errors, and the formatter lifts it to 81.8%, so it is mostly a format issue (the question asks for a numerator or denominator, the program returns the whole fraction).

**Typical errors** (first 20 of 28 raw SFT errors): 9 *answer-component* errors (`Fraction(45, 54)` gives 5/6, gold 6); 3 format mismatches (0.053 vs 53/1000); 2 power-of-ten slips in unit conversion; 2 equation errors (invalid code, or dividing instead of multiplying); 3 misread problems; 1 float artefact. Most errors concern answer format and question reading, not arithmetic.

**Failed attempts.** (1) First zero-shot scores were 44.1% and 4.6% because the extractor kept markdown bold and units ("5 см"); re-scoring the same generations gave 72.2% / 71.2%, so normalisation mattered more than any prompt change. (2) My sandbox lacked `__import__`, so `from fractions import Fraction` silently failed and gave empty answers. (3) Self-consistency (5 program votes) was too slow on a T4 and was interrupted, so no result is reported. Not attempted: fine-tuning MamayLM, and DPO with `typical_errors` as rejected answers. Private leaderboard: 0.52426 (because after realizing the model didn't have permission for imports I didn't have enough time to rerun everything, so almost half of the submission is just zeroes).

## Conclusion

> On the same 306-problem split, the best prompting strategy (Gemma tool use) reaches 79.4%, while LoRA SFT on 1,117 answer-verified programs reaches 90.9% (95.4% with a post-hoc formatter). Remaining errors are mostly about answer format; next steps are format-aware targets, self-consistency and DPO with `typical_errors`.
