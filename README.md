<div align="center">

# MetaTTT-VLA-JEPA

### Phase-Aware Test-Time Training and Transactional Fast-Weight Adaptation on VLA-JEPA

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Backbone](https://img.shields.io/badge/Backbone-VLA--JEPA%20%7C%20V--JEPA2-1F4E79)](#overview)
[![Tests](https://img.shields.io/badge/Test%20Suite-Unit%20%26%20M5%20Controls-1B9E77)](#quick-start)
[![License](https://img.shields.io/badge/License-Apache--2.0%20%2F%20MIT-1B9E77.svg)](#license)

</div>

---

## Overview

**MetaTTT-VLA-JEPA** is an executable research implementation of **Phase-Aware Meta Test-Time Training (MetaTTT)** built on top of the [VLA-JEPA](https://github.com/ginwind/VLA-JEPA) (`starVLA`) backbone. Rather than adapting indiscriminately on all videos or full episode durations, MetaTTT diagnoses a manipulation phase, retrieves phase-aligned source episodes, and performs transactional LoRA updates exclusively on matching phase tokens with explicit rollback safety gates.

### Core Capabilities

- **Phase-Masked Video JEPA TTT (`metattt/losses/`, `metattt/data/`)**: Exact dual-view decoding, phase-window tubelet masking, per-video normalized masked JEPA loss, and leakage-safe held-out token splits.
- **Transactional Adaptation Lifecycle (`metattt/adaptation/`)**: Shared-policy LoRA whitelist, independent TTT optimizer, episode-isolated fast state, and atomic snapshot / commit / rollback gates.
- **Phase Embedding Index & Live Query Bridge (`metattt/memory/`, `metattt/evaluation/`)**: V-JEPA2 phase-masked pooling adapter, optional FAISS candidate backend, and condition-locked 5-arm M5 controller (`No-TTT`, `correct-phase`, `full-video`, `wrong-phase`, `random`).
- **Oracle Phase Diagnostics & Articulated Fixture Resolver (`metattt/diagnostics/`, `metattt/localization/`)**: Dependency-light LIBERO BDDL resolver and contact-boundary state machine.

---

## Empirical Diagnostics & Key Findings

<div align="center">
  <img src="assets/fig_contact_specificity.png" width="96%" alt="MetaTTT Contact-Phase Specificity and Negative-Bank V3 Audit" />
</div>

### 1. Contact-Phase Alignment Specificity (Ascend 910B3, 3 Seeds × 6 TTT Steps)

Comparing true contact targets (`offset = 0`, `[c-2, c+3)`) against shifted non-contact windows (`−16` / `−32` frames) on the same videos demonstrates that **phase alignment is critical** for positive held-out improvement and commit stability:

| Source Pool | Contact Target (`offset=0`) | Non-Contact (`−16` frames) | Non-Contact (`−32` frames) | Contact Gain over Non-Contact |
|---|:---:|:---:|:---:|:---:|
| **Related** | **+1.693e-5** (`3/3` commit) | +0.302e-5 (`2/3`) | +0.894e-5 (`2/3`) | **+1.095e-5** |
| **Harmful** | **+1.291e-5** (`2/3` commit) | +0.409e-5 (`2/3`) | −0.668e-5 (`2/3`) | **+1.421e-5** |
| **Irrelevant** | **+1.717e-5** (`3/3` commit) | −1.204e-5 (`1/3`) | −0.199e-5 (`1/3`) | **+2.418e-5** |

### 2. Full 40-Run Negative-Bank V3 Audit (8 Conditions × 5 Seeds)

Across a controlled 40-run matrix (`completed=40, failed=0`, matched `2.5` token mass), `related_all40` (`+1.688e-5`, `4/5` commit) and `irrelevant_noncontact_all50` (`+2.003e-5`, `4/5` commit) exhibit sign-flipping paired differences across seeds (mean `−3.15e-6`). This establishes an important negative finding (`docs/robointer_negative_bank_v3_full_20261004.md`): **masked future-latent loss alone is sensitive to contact presence but insufficient as a task-relevance selection objective**, motivating action-aligned TTT objectives.

---

## Repository Structure

```text
MetaTTT-VLA-JEPA/
├── assets/                  # Publication figures (300 DPI PNG & SVG) & architecture diagram
├── metattt/                 # Core MetaTTT package (110 modules)
│   ├── adaptation/          # Transactional LoRA snapshot/commit/rollback & cumulative context
│   ├── backbones/           # VLA-JEPA & V-JEPA2 phase pooling adapters
│   ├── data/                # Dual-view decoders, phase-bank & contact-context loaders
│   ├── diagnostics/         # Oracle phase state machine & contact boundary monitors
│   ├── evaluation/          # Condition-locked M5 controller & eligibility gates
│   ├── localization/        # LIBERO BDDL target & articulated fixture resolvers
│   ├── losses/              # Phase-masked JEPA loss
│   ├── memory/              # Deterministic & FAISS phase-embedding retrieval index
│   └── scripts/             # Bank builders, NPU sweeps, and registered study runners
├── starVLA/                 # Upstream VLA-JEPA backbone with thin MetaTTT hooks
├── configs/                 # Model, bank, and study YAML configs
├── tests/                   # Comprehensive unit, integration, and smoke test suite
├── docs/                    # Framework design, M5 baseline, audits & DEVELOPMENT_LOG.md
├── pyproject.toml
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt
pip install -e .
pytest tests/
```

For full engineering milestones, safety gates, and M5 baseline verification details, see [`docs/framework_design.md`](docs/framework_design.md), [`docs/m5_real_policy_baseline.md`](docs/m5_real_policy_baseline.md), and [`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md).

---

## Acknowledgements & Citation

Built upon [VLA-JEPA (`starVLA`)](https://github.com/ginwind/VLA-JEPA). We thank the upstream authors for releasing the base framework and checkpoints.

```bibtex
@misc{metattt_vla_jepa_2026,
  title  = {MetaTTT-VLA-JEPA: Phase-Aware Test-Time Training for Vision-Language-Action Models},
  author = {dcsnkj},
  year   = {2026},
  url    = {https://github.com/dcsnkj/MetaTTT-VLA-JEPA}
}
```

## License

Upstream `starVLA/` components follow the original [VLA-JEPA](https://github.com/ginwind/VLA-JEPA) license; `metattt/` extensions are released under the MIT License.
