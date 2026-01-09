# Week 10 — Day 2: LLM Training Dynamics

## Goal
Develop practical intuition for **training stability** in large language models by reproducing common dynamics on a small, controllable NumPy task.

We focus on the mechanics behind:
- LR warmup + decay
- gradient clipping
- AdamW (decoupled weight decay)
- batch size effects (noise vs stability)

## Outcome
By the end you will be able to:
- Explain why warmup helps early optimization stability
- Diagnose exploding gradients and mitigate with clipping
- Explain why AdamW uses *decoupled* weight decay (vs L2 penalty inside loss)
- Reason about batch-size tradeoffs and gradient noise

## How to Start
Open:
- `llmtrain_student_lab.ipynb`

Run top-to-bottom.

## Lab Rules
- Offline-only.
- No hardcoded outputs.
- Deterministic RNG.

## Out of Scope
- Training a real Transformer on text
- Mixed precision / distributed training
- Tokenizers / dataset pipelines (covered elsewhere)

## Dataset + Why
We use a deterministic synthetic multiclass classification task with controllable difficulty. This isolates optimization effects while staying runnable on any machine.

---

## Sections / Tasks

### 0 — Setup + baselines
- Create dataset + train/val split
- Implement accuracy + loss

### 1 — Instability with bad LR
- Show divergence / oscillation with too-large LR (SGD)

### 2 — Warmup + decay
- Implement a warmup + cosine decay scheduler
- Compare training curves vs constant LR

### 3 — Gradient clipping
- Implement global-norm clipping
- Show how it prevents blow-ups under aggressive LR

### 4 — Adam vs AdamW
- Implement Adam update
- Implement AdamW with decoupled weight decay
- Compare convergence and weight norms

### 5 — Batch size effects
- Compare small batch vs full batch for the same optimizer

---

## Checkpoint Questions
1. Why is LR warmup especially common in Transformers?
2. What does gradient clipping actually do geometrically?
3. Why is AdamW preferred over “L2 regularization inside the loss” for adaptive optimizers?
4. How does batch size change gradient noise and generalization?

## Interview Angles / Gotchas
- Clipping should be applied to the gradient **before** the update.
- Decoupled weight decay acts directly on weights each step.
- Schedules should use *step count* not epoch count in large-scale training.

## Submission Expectations
- Completed notebook
- All `check()` invariants pass
- You can explain observed training curves

## Stretch Problems
- Add EMA of weights and compare val accuracy.
- Implement linear warmup + inverse-sqrt decay.
- Add label smoothing and compare stability.
