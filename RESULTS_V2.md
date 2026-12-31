# Field-Regulated Adaptive Lattice Network (FRALN) — Multi-Seed Rollout Validation (`RESULTS_V2.md`)

**Author:** Dr. Jayashankar Selvadurai (Independent Observer)  
**Date:** December 2026  
**Status:** Controlled synthetic mechanism benchmark completed (5 seeds). Empirical transfer pending (`EMPIRICAL_VALIDATION.md`).

## Summary

We evaluated a persistent metabolic reserve mechanism inside a **Field-Regulated Adaptive Lattice Network (FRALN)** on a 50-step 1D ecological rollout under unseen initial landscapes and an unseen drought + heat shock (steps 15–30), comparing against an unconstrained feedforward baseline, hard and smooth output growth caps, and a standard `GRUCell` baseline across 5 random seeds (`[0, 1, 2, 3, 4]`).

**Core finding:** Across all 5 seeds, **FRALN (Reserve Only)** outperformed both the unconstrained baseline and the GRU baseline in shock RMSE, seed-to-seed variance, and cumulative post-cap update energy. Output-level growth caps (both hard and smooth) reduced constraint violations to near zero but introduced optimization friction that degraded accuracy relative to reserve-only gating.

## Experimental Setup

- **World:** 16 connected patches in a 1D ring lattice (`water`, `nutrients`, `biomass`), evolving via local diffusion, rainfall, nutrient uptake, and heat stress.
- **Training:** Normal worlds (no shock), 60 epochs, Adam (`lr=0.02`), seeds `0..4`.
- **Evaluation:** Held-out landscapes (seeds `100..104`) with a drought + heat shock applied during steps 15–30.
- **Accounting:** Update energy (`delta.abs().mean()`) is measured **post-cap** so the metabolic reserve is charged only for executed state changes.

## Results (5-Seed Mean ± Std)

### 1. Reserve vs. Growth Cap Ablation (`rollout_budget_multiseed.py`)

| Variant | Shock RMSE | Violations | Energy Spent | Final Reserve |
|---|---:|---:|---:|---:|
| Full Persistent FRALN (Reserve + Hard Cap) | 0.1595 ± 0.0613 | **0.0000 ± 0.0000** | 2.2888 ± 1.1606 | 0.5859 ± 0.2784 |
| No reserve (Hard Cap only) | 0.1576 ± 0.0611 | **0.0000 ± 0.0000** | 3.0449 ± 1.6412 | 0.8000 ± 0.0000 |
| **No growth cap (Reserve Only)** | **0.1098 ± 0.0198** | 0.0004 ± 0.0003 | **2.1754 ± 1.1842** | 0.6140 ± 0.1133 |
| Unconstrained baseline | 0.1755 ± 0.0977 | 0.0009 ± 0.0015 | 3.7963 ± 1.0865 | 0.8000 ± 0.0000 |

### 2. Smooth Barrier vs. Hard Cap vs. GRU (`rollout_smooth_vs_gru.py`)

| Variant | Shock RMSE | Violations | Energy Spent | Final Reserve |
|---|---:|---:|---:|---:|
| FRALN + Smooth Barrier | 0.1563 ± 0.0542 | 0.0001 ± 0.0000 | 2.3748 ± 0.8758 | 0.5815 ± 0.2285 |
| FRALN + Hard Cap | 0.1595 ± 0.0613 | **0.0000 ± 0.0000** | 2.2888 ± 1.1606 | 0.5859 ± 0.2784 |
| **FRALN (Reserve Only)** | **0.1098 ± 0.0198** | 0.0004 ± 0.0003 | **2.1754 ± 1.1842** | 0.6140 ± 0.1133 |
| GRU Baseline (`hidden_dim=12`) | 0.1266 ± 0.0762 | 0.0003 ± 0.0006 | 2.7438 ± 0.9393 | — |

## Key Takeaways

1. **Persistent metabolic reserve beats unconstrained and recurrent baselines:** Relative to the unconstrained baseline, **FRALN (Reserve Only)** reduced shock RMSE (`0.1098` vs. `0.1755`), cut seed-to-seed variance by ~5× (`± 0.0198` vs. `± 0.0977`), and lowered energy spent by ~43% (`2.1754` vs. `3.7963`). Relative to the `GRUCell` baseline, it achieved lower RMSE (`0.1098` vs. `0.1266`), ~3.8× lower variance (`± 0.0198` vs. `± 0.0762`), and ~21% less energy spent (`2.1754` vs. `2.7438`).
2. **Smooth vs. hard output caps:** Replacing the hard `torch.minimum` clamp with a differentiable `tanh` barrier slightly improved RMSE (`0.1563` vs. `0.1595`) and variance (`± 0.0542` vs. `± 0.0613`) while keeping violations near zero (`0.0001`). However, both capped variants remained worse than reserve-only gating on rollout accuracy.
3. **Scope and limitations:** These results come from a controlled 1D synthetic simulator. They provide mechanism-level evidence for resource-gated rollout stability, not proof of biological equivalence or real-world empirical superiority.

## Reproduction

```bash
python rollout_budget_multiseed.py
python rollout_smooth_vs_gru.py
```

## Next Steps

- Execute site-held-out empirical validation on **NEON** soil-process tensors (`DP1.00041.001`, `DP1.00094.001`, `DP1.00095.001`) and **FLUXNET / AmeriFlux** flux data per `EMPIRICAL_VALIDATION.md`.
- Test constraint mismatch and sensor-dropout perturbations under repeated drought pulses.
- Evaluate slow topology adaptation (link pruning/regrowth under maintenance cost).
