# engagement-recommender
Engagement Recommender with Multi-Task Ranking &amp; Off-Policy Evaluation
# Multi-Task Ranker (build-plan §6, implemented)

A runnable PyTorch implementation of the ranking centerpiece: the architecture
ladder (shared-bottom → MMoE → PLE), a DCNv2 cross block, multi-task heads, the
joint loss, per-head calibration, and the value-function fusion. Train →
calibrate → fuse runs end-to-end on synthetic data so you can verify the wiring
before connecting KuaiRand.

## Run it

```bash
pip install torch scikit-learn numpy
python train.py
```

This trains all three backbones on synthetic correlated engagement labels and
prints per-task AUC, the ECE drop from calibration, and the fused value-score
range. Expect the GBDT-vs-deep and shared-bottom-vs-MMoE-vs-PLE comparison to be
your headline ablation once you're on real data.

## File map

| File | Role | Build-plan tie-in |
|---|---|---|
| `config.py` | Feature schema + model/task config (dataclasses) | the only thing you edit to retarget KuaiRand |
| `features.py` | Sparse embeddings + dense normalization | §6d feature layer |
| `layers.py` | `CrossNetV2`, `Expert`, `Gate`, `Tower` | DCNv2 cross + MoE primitives |
| `mmoe.py` | `SharedBottom`, `MMoE` backbones | §6b rungs 1–2 |
| `ple.py` | `PLE` with CGC layers | §6b rung 3 (the seesaw fix) |
| `ranker.py` | `MultiTaskRanker` ties it together | the full model |
| `losses.py` | Weighted / uncertainty multi-task loss | §6e joint loss |
| `calibration.py` | Platt / isotonic + ECE | §6e calibrate-before-fuse |
| `value_function.py` | Calibrated-prediction fusion | §6c the value function |
| `train.py` | train → early-stop → calibrate → fuse demo | the full §6 flow |

## The three things this code is built to demonstrate

1. **The architecture ladder is a real ablation.** Flip `ModelConfig.backbone`
   between `shared_bottom`, `mmoe`, `ple` and report the per-task metric deltas.
   PLE's separated shared/task-specific experts are what address the multi-task
   "seesaw"; show that empirically rather than asserting it.

2. **Calibration is the glue.** The value function multiplies and adds task
   *probabilities*, which is only valid if they're calibrated. `train.py` prints
   ECE before/after — that drop is a result worth putting in the writeup.

3. **The value function is where the objective lives.** `ValueWeights` makes the
   click-gate × engagement trade-off explicit and tunable. Sweep the weights to
   produce the accuracy ↔ watch-time ↔ diversity frontier from §6c — that
   sensitivity analysis is the memorable "how engagement gets optimized" result.

## Swapping in KuaiRand

Everything except the data loader is dataset-agnostic. To go live:

1. **Edit `config.py`**: set real `vocab_size`s (reserve index 0 for OOV/pad)
   and list your dense features. Keep the three tasks or add `like`/`follow`.
2. **Replace `make_synthetic_loaders`** in `train.py` with a KuaiRand loader
   that yields the same `(sparse_tensor, dense_tensor, label_tensor)` shape.
   Critical: build it on the **temporal split** from build-plan §3 — earliest
   interactions train, latest test, no shuffling across the time boundary.
3. **Use a debiased watch target.** Don't regress raw watch-time; regress
   watch-*ratio* or a duration-bucketed quantile (the duration-bias point from
   §2/§6c), and map it to the `watch_ratio` task.
4. **Then evaluate properly.** This demo prints AUC for a smoke test; the real
   project reports NDCG/Recall/MAP per task plus the beyond-accuracy metrics,
   and feeds the fused score into the bandit/OPE layer from §7.

## What this intentionally leaves for later

Distributed training over sharded embedding tables, a real feature store, and
streaming updates are the §10 "what changes at scale" items — out of scope for a
single-machine portfolio build, but worth naming;
