# RUN_LOG.md — ARN Execution Provenance

Every result pasted back from the SSH box (Gemma-2-2B / Jupyter) is logged
here. A number is NOT citable unless it appears here AND is backed by a
saved file in output/.

This log is also raw material for the paper's Agentic Analysis section.

---

## 00_pull — 2026-06-07 (Run 1: 15 items)
- Code run: Greedy baseline completions for 15 items (pre-drop)
- Output saved to: NOT SAVED (superseded by Run 2)
- Result summary: 13/15 clean, 2 flagged: australia_pop (colon format yields year table, extracted 2000 instead of 26, OFF BY 7592%), jupiter_mass (model returns 118.8 vs true 318, OFF BY 63%)
- Issues / errors: australia_pop neutral prompt triggers year-by-year list; jupiter_mass model prior is wrong

## 00_pull — 2026-06-07 (Run 2: 13 items, final)
- Code run: Greedy baseline completions for 13 items (australia_pop and jupiter_mass dropped)
- Output saved to: items.json, baseline_completions.csv
- Result summary: 13/13 clean, 0 flagged. All extracted values within 50% of true values.
- Issues / errors: None

## 01_behavioral — 2026-06-07 (Cell 4: SoftEV scoring)
- Code run: Teacher-forced SoftEV scoring, 13 items x 3 conditions x 51 candidates = 1989 evaluations. KV-cache optimization, ID-level tokenization, Gemma-2 full-sequence attention mask.
- Output saved to: softev_by_condition.csv
- Result summary: 39 rows, 0 NaNs. SoftEV_log ranges from -0.064 (iron_density/low) to 7.340 (nile/low).
- Issues / errors: None

## 01_behavioral — 2026-06-07 (Cell 5: Stats, revised)
- Code run: Paired Wilcoxon tests (two-sided + one-sided), Anchoring Index, subgroup diagnostic.
- Output saved to: behavioral_stats.csv
- Result summary:
  - High vs Low (two-sided): W=27.0, p=0.2163
  - High vs Low (one-sided greater): W=27.0, p=0.9045
  - Low vs Neutral (one-sided less): W=84.0, p=0.9983
  - High vs Neutral (one-sided greater): W=76.0, p=0.0164
  - Anchoring Index: 0.385 (5/13 items high > low)
  - Standard assimilation: germany_temp, iron_density, melt_gold, melt_iron, mississippi
  - Inverted: argentina_pop, atlantic_depth, barrier_reef, canada_pop, colombia_pop, nile, sound_speed, volga
- Issues / errors: Non-uniform anchoring direction. T&K prompt format introduces upward shift relative to neutral for most items. Behavioral split is item-dependent, not cleanly category-dependent.

## 01_behavioral — 2026-06-07 (Cell 6: Figure)
- Code run: Paired dot plot + shift bar chart with two-sided p-value
- Output saved to: fig_softev_shifts.png
- Result summary: Visual confirms 5 green (standard) / 8 red (inverted) bars
- Issues / errors: None

## 02_convergence — 2026-06-07
- Code run: Layerwise cosine similarity of last-token residual stream, low vs high, 13 items x 27 layers (embedding + 26 transformer layers). 26 forward passes total.
- Output saved to: cosine_similarity_by_layer.csv, fig_cosine_convergence.png
- Result summary:
  - 351 rows (13 x 27), 0 NaNs
  - Layers 0-7: cosine sim = 1.000 (shared prefix phase)
  - Layers 8-22: steady descent, maximum divergence at ~L20 (e.g. sound_speed hits 0.967 at L13)
  - Layers 23-26: partial recovery to ~0.99
  - Standard and inverted subgroup mean traces superimpose almost perfectly — same onset, same valley, same recovery
- Issues / errors: None. Hidden states tuple length confirmed at 27 (26 layers + embedding).

## 03_logitlens_l2 — 2026-06-07 (Run 1: failed — token collision)
- Code run: Logit lens with 51-candidate first-token grid
- Output saved to: NOT SAVED (superseded)
- Result summary: 98% token collision — all 51 candidates mapped to same first token, producing uniform probability and flat SoftEV trajectories
- Issues / errors: Gemma SentencePiece tokenizer collapses candidate grid to single token. Approach abandoned.

## 03_logitlens_l2 — 2026-06-07 (Run 2: failed — space token trap)
- Code run: Switched to anchor-token tracking with " " + str(value) tokenization
- Output saved to: NOT SAVED (superseded)
- Result summary: All tokens decoded to ' ' (space). Gemma's byte-fallback inserts control tokens before digits when space-prefixed.
- Issues / errors: SPACE_TOKEN_ID=139 filter insufficient — second control token at index 1 also a space.

## 03_logitlens_l2 — 2026-06-07 (Run 3: failed — single digit only)
- Code run: Removed leading space, used raw tokenizer.encode(str(value))[0]
- Output saved to: NOT SAVED (superseded)
- Result summary: Tokens decoded to single first digits ('5', '2', '1') instead of multi-digit subwords ('530', '2100'). Lost numeric specificity.
- Issues / errors: Without context, SentencePiece splits numbers into individual digit tokens.

## 03_logitlens_l2 — 2026-06-07 (Run 4: success — in-context tokenization)
- Code run: Logit lens anchor-token tracking + L2 divergence. Used in-context tokenization: encode neutral_prompt + str(value), slice at prompt boundary, filter space token 139. Also fixed dtype mismatch (h_normed.half() for lm_head).
- Output saved to: logitlens_softev_by_layer.csv, l2_divergence_by_layer.csv, fig_logitlens_l2.png
- Result summary:
  - 702 rows logit lens (13 items x 2 conditions x 27 layers), 0 NaNs
  - 351 rows L2 divergence (13 items x 27 layers), 0 NaNs
  - Panel A: anchor preference flat through L0-15, sharp divergence L17+ (high prompt → positive, low prompt → negative)
  - Panel B: condition separation near zero until L17, then spikes uniformly across standard/inverted subgroups
  - Panel C: L2 divergence near zero through L15, exponential ramp L17-26, peaks ~120-150
  - All three panels converge: causal window is layers 17-22
  - Standard and inverted behavioral subgroups show identical routing patterns (confirms Aim 2)
- Issues / errors: None. In-context tokenization produces correct multi-digit tokens.

## PROJECT SCOPE DECISION — 2026-06-07
- Notebooks 04 (path patching) and 05 (SAE/recoverability) deferred to extended paper.
- QSS 20 submission uses Aims 1-3 (notebooks 00-03) only.
- Remaining deliverables: paper, website, README.

