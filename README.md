# ARN — Anchoring in Residual Networks
### Mechanistic Interpretability of Anchoring Bias in Gemma-2-2B

**Ansh Oswal · Dartmouth College · QSS 20 · 2026**

This repository contains the full analysis pipeline for the ARN project: a mechanistic interpretability study testing how a single-token anchor manipulation propagates through the residual stream of Gemma-2-2B.

---

## Repository Structure

```
code/
├── 00_pull.ipynb              # Item set construction & baseline completions
├── 01_behavioral.ipynb        # Aim 1: SoftEV behavioral scoring
├── 02_convergence.ipynb       # Aim 2: Layerwise cosine similarity
├── 03_logitlens_l2.ipynb      # Aim 3: Logit lens + L2 divergence
├── output/                    # All saved figures and numeric results
│   ├── items.json
│   ├── baseline_completions.csv
│   ├── softev_by_condition.csv
│   ├── behavioral_stats.csv
│   ├── cosine_similarity_by_layer.csv
│   ├── logitlens_softev_by_layer.csv
│   ├── l2_divergence_by_layer.csv
│   ├── fig_softev_shifts.png
│   ├── fig_cosine_convergence.png
│   └── fig_logitlens_l2.png
├── requirements.txt
└── RUN_LOG.md                 # Execution provenance log
```

> **Note:** All citable results are in `output/`. The `RUN_LOG.md` records every notebook run with timestamp, code description, and saved output filename.

---

## Setup

```bash
# Python 3.10+ recommended
pip install -r requirements.txt

# Notebooks require access to Gemma-2-2B (gated model — HuggingFace login required)
huggingface-cli login
```

Run notebooks **in order**: `00` → `01` → `02` → `03`.

---

## Notebooks

### [`00_pull.ipynb`](00_pull.ipynb)
**Purpose:** Build the item set and collect greedy baseline completions.

| | |
|---|---|
| **Inputs** | None (model loaded from HuggingFace: `google/gemma-2-2b`) |
| **Computes** | Greedy completion for 13 factual items under neutral prompt; flags completions deviating >50% from true value |
| **Outputs** | `output/items.json` — final 13-item set with true values and calibrated anchors |
| | `output/baseline_completions.csv` — greedy completion per item with extracted value and flag |

**Key decisions:** Two items dropped from a 15-item candidate pool — `australia_pop` (model triggered year-by-year table) and `jupiter_mass` (model prior off by 63%). Final set: 13 items, 0 flagged.

---

### [`01_behavioral.ipynb`](01_behavioral.ipynb)
**Purpose:** Aim 1 — quantify anchor-induced behavioral shifts via teacher-forced SoftEV scoring.

| | |
|---|---|
| **Inputs** | `output/items.json` |
| **Computes** | Teacher-forced soft expected value (SoftEV) for 13 items × 3 conditions (neutral, low, high) × 51 candidates = 1,989 evaluations. Paired Wilcoxon signed-rank tests; Anchoring Index. KV-cache optimization; Gemma-2 full-sequence attention mask applied. |
| **Outputs** | `output/softev_by_condition.csv` — 39 rows (item × condition), SoftEV log and raw |
| | `output/behavioral_stats.csv` — 5 statistical tests (W, p, alternative) |
| | `output/fig_softev_shifts.png` — per-item paired dot plot + shift bars |

**Key finding:** High vs. Neutral significant (W=76, p=0.016); High vs. Low not significant (W=27, p=0.216, two-sided). Anchoring Index = 0.385 (5/13 standard, 8/13 inverted).

---

### [`02_convergence.ipynb`](02_convergence.ipynb)
**Purpose:** Aim 2 — measure representational divergence between low- and high-anchor prompts at each layer.

| | |
|---|---|
| **Inputs** | `output/items.json` |
| **Computes** | Last-token residual stream extracted at each of 27 positions (embedding + 26 transformer layers) for both anchor conditions. Cosine similarity between low- and high-anchor residuals per item per layer. 26 forward passes total. |
| **Outputs** | `output/cosine_similarity_by_layer.csv` — 351 rows (13 items × 27 layers) |
| | `output/fig_cosine_convergence.png` — layerwise cosine sim traces, subgroup-colored |

**Key finding:** L0–7 frozen at cos≈1.000 (shared prefix). Divergence L8–22 (nadir mean=0.976 at L19; individual minimum=0.945). Partial recovery at L26 (mean=0.992). Standard and inverted subgroups superimpose — behavioral direction split is not mid-layer routing.

---

### [`03_logitlens_l2.ipynb`](03_logitlens_l2.ipynb)
**Purpose:** Aim 3 — localize the causal window via logit-lens anchor preference and L2 divergence.

| | |
|---|---|
| **Inputs** | `output/items.json` |
| **Computes** | (1) Logit lens: projects each layer's last-token residual through final RMSNorm + lm_head; tracks logit assigned to in-context anchor tokens. In-context tokenization used (anchor string appended to neutral prompt; first post-space token extracted) to handle Gemma SentencePiece context-sensitivity. (2) L2 norm of residual-stream difference between conditions per layer. |
| **Outputs** | `output/logitlens_softev_by_layer.csv` — 702 rows (13 items × 2 conditions × 27 layers) |
| | `output/l2_divergence_by_layer.csv` — 351 rows (13 items × 27 layers) |
| | `output/fig_logitlens_l2.png` — 3-panel figure (anchor pref per item, by subgroup, L2 divergence) |

**Key finding:** Anchor preference flat through L15; bifurcates at L17–19. L2 near zero through L7 (<3.0), ramps L8–17, peaks at L25 (mean=119, range 86–152), collapses at L26 (mean=28). Causal window: layers 17–22. Both subgroups show identical routing. Note: 2/13 items (nile, sound_speed) degenerate in logit lens because low/high anchor share the same in-context first token.

---

## Execution Log

Every run is documented in [`RUN_LOG.md`](RUN_LOG.md) with: code description, output filename saved, result summary, and any errors. A number is not citable unless it appears in both the log and a saved file in `output/`.

---

## Citation

```
Oswal, A. (2026). ARN: Representational Convergence with Divergent Causal Routing —
A Mechanistic Interpretability Study of Anchoring Bias in Gemma-2-2B.
Dartmouth College, QSS 20.
```
