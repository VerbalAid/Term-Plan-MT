# TermPlanMT

**Graph-Grounded Terminology Planning for French–English Regulatory Medical Document Translation**

> Darragh Kerins · UPV/EHU  
> Evaluated on EMA KEYTRUDA SmPC Section 4.8 (126 segments, FR→EN)

---

## Overview

TermPlanMT is a four-stage MT pipeline that augments neural machine translation with structured MedDRA terminology planning:

![TermPlanMT four-stage pipeline](docs/paper/figures/figure_pipeline_four_stage.png)

```
FR SmPC → [NER] → [Grounding] → [Planning] → [Decoding] → EN output
```

The system grounds adverse-event terms extracted by BioMistral-7B into a Neo4j MedDRA v28 knowledge graph, selects globally consistent English renderings via `compute_global_locks()`, and enforces them during decoding via soft logit bias or hard beam constraints.

**Key finding:** at 39% Concept Coverage Rate (CCR), graph-augmented systems cannot outperform simple baselines. NER span quality — not graph retrieval or decoding strategy — is the binding constraint.

---

## Ablation Systems

| ID | Model | Graph | Enforcement |
|----|-------|-------|-------------|
| S1 | NLLB-200 600M | No | None |
| S2 | Mistral-7B (doc context) | No | None |
| S3 | Mistral + GraphRAG | Yes | None |
| S4 | S3 + reranking | Yes | Soft |
| S5 | NLLB / Mistral + logit boost | Yes | Hard |
| S6 | NLLB + glossary oracle | Oracle | Hard |

S1 = NMT lower bound. S2 = LLM with full document context. S3 = key novel condition. S6 isolates term-source quality from graph retrieval.

---

## Requirements

```
Python >= 3.10
Neo4j 5 Community (Docker Compose) or Neo4j Aura (webapp / cloud)
MedDRA v28 flat-file release (academic licence via MSSO)
```

**Python dependencies** (install via `pip install -r requirements.txt`):

- `transformers`, `peft` — BioMistral-7B inference and LoRA fine-tuning
- `bitsandbytes` — 4-bit quantisation (Condition A, zero-shot NER)
- `neo4j` — Python driver for TermGraph runtime API
- `sacrebleu` — BLEU and chrF++ evaluation
- `rapidfuzz` — fuzzy string matching in graph grounding (≥90% threshold)
- `pandas`, `matplotlib` — result export (CSV, PNG)

Optional: `pip install unbabel-comet` for COMET in `evaluate.py` (Python 3.12 recommended).

---

## Setup

### 1. MedDRA Knowledge Graph

```bash
docker compose up -d neo4j
PYTHONPATH=. python data/build_graph.py
```

The graph contains **84,404 concept nodes** and **91,082 PT/LLT fuzzy index entries**. Construction: ASCII parsing → French label indexing → Neo4j loading → `TermGraph` API (`pipeline.py`, `webapp/graph.py`).

### 2. NER

Two conditions (see [`docs/NER_FINETUNING.md`](docs/NER_FINETUNING.md)):

| Condition | Model | CCR | Notes |
|-----------|-------|-----|-------|
| A (baseline) | BioMistral-7B zero-shot, 4-bit | 39.0% (184/472) | Hallucinates *hypothyroïdie* in 92/127 segments |
| B (fine-tuned) | BioMistral-7B + QUAERO LoRA | 36.4% (211/580) | Cleaner boundaries, no hallucination |

Segment files: `data/section48/segments_ner_biollm.jsonl`, `segments_ner_unsloth_full.jsonl`.

### 3. Run Systems

```bash
python run_pipeline.py --system S1 --segments data/section48/segments_ner_biollm.jsonl
python run_pipeline.py --system S2
python run_pipeline.py --system S3   # requires Neo4j
python run_pipeline.py --system S4
python run_pipeline.py --system S5
python run_pipeline.py --system S6 --glossary data/section48/gold_glossary.json
```

Full paper reproduction: `./rerun_all.sh`

---

## Evaluation

```bash
# BLEU, chrF++, COMET, HTM, rHTM, HRA, CCR, term drift
python evaluate.py --results-dir results/ner_biollm --segments data/section48/segments_ner_biollm.jsonl

# Unified eval + plots
python tools/eval_pipeline.py
python tools/plot_figures.py

# Inter-rater κ and annotation figures
PYTHONPATH=. python tools/inter_annotator_kappa.py
```

Bootstrap ΔBLEU CIs: `results/ner_biollm_finetuned/figures/bleu_delta_bootstrap_95ci.csv` (2,000 resamples, seed 42).

---

## Metrics

| Metric | What it measures |
|--------|-----------------|
| BLEU / chrF++ | Surface lexical overlap with reference |
| COMET | Neural quality (reference-aware) |
| HTM | Ontology fidelity: alignment with MedDRA preferred terms |
| rHTM | HTM of the certified human reference (ceiling: 0.151–0.178) |
| HRA | `1 − \|HTM_hyp − HTM_ref\|`: register-aware agreement with professional practice |
| CCR | Grounded spans / extracted spans (NER precision diagnostic) |
| Term drift | `(D−1)/(N−1)` where D = distinct renderings across N segments |

> **Note:** HTM is recall-dependent on NER quality. Compare HTM only within the same NER condition. The rHTM ceiling (~0.15–0.18) means even a perfect system cannot exceed this score without diverging from professional SmPC translation practice.

Details: [`docs/CANONICAL_METRICS.md`](docs/CANONICAL_METRICS.md)

---

## Key Results

**Baseline NER (CCR = 39.0%)**

| System | BLEU | chrF++ | COMET | HTM | HRA |
|--------|------|--------|-------|-----|-----|
| S1 NLLB | 22.89 | 37.14 | 0.639 | 0.321 | 0.672 |
| S2 Mistral | 22.51 | 39.95 | 0.637 | 0.413 | **0.743** |
| S3 GraphRAG | 10.39 | 34.36 | 0.586 | 0.397 | 0.601 |
| S5 Mist+boost | 10.32 | 34.32 | 0.585 | 0.380 | 0.607 |
| Reference | — | — | — | 0.151 | 1.000 |

- At low CCR, graph-augmented systems lag S1/S2 on lexical metrics because enforced MedDRA terms diverge from both source French and reference English.
- S2 leads HRA (0.743): register-appropriate phrasing without hard locks.
- Fine-tuned NER yields **≈+7 BLEU** for graph-augmented Mistral (95% CIs exclude zero).

Paper: [`docs/paper/MT_Paper.pdf`](docs/paper/MT_Paper.pdf)

---

## Three Unsolved Challenges

The annotation study (9 segments, 2 professional medical translators, κ = 0.18 after adjudication) identifies these as research problems, not implementation bugs:

1. **Multi-token adverse-event extraction** — NER must capture phrases (*immune-mediated pneumonitis*), not just head nouns. At 60% NOT_IN_GRAPH, CCR cannot support graph-augmented MT.

2. **Register-dependent acronym expansion** — ITK (French) ↔ TKI (English); RCP ↔ SmPC. The correct expansion is a register decision. General-purpose models like NLLB lack these language-pair mappings; S2's document-context inference outperforms S5's hard enforcement on HRA.

3. **Synonym alignment** — Professional translators deliberately deviate from MedDRA preferred terms (hypernyms in tables, descriptive synonyms in narrative). Ontology-optimal (↑HTM) ≠ practice-optimal (↑HRA). No single lock fits both registers.

---

## MedDRA Lookup Webapp

Interactive lookup UI (Render): see [`webapp/README.md`](webapp/README.md) and [`webapp/DEPLOY.md`](webapp/DEPLOY.md).

```bash
python webapp/generate_secrets.py   # Render secrets
```

### Screenshots

![Webapp home](docs/webapp-images/01-home.png)
![Login](docs/webapp-images/02-login.png)
![Search (FR)](docs/webapp-images/03-search-fr.png)
![Results](docs/webapp-images/04-results.png)
![Hierarchy view](docs/webapp-images/05-hierarchy.png)
![Parents & children](docs/webapp-images/06-parents-children.png)
![Context LLM](docs/webapp-images/07-context-llm.png)
![Health](docs/webapp-images/08-health.png)

---

## Reproducibility

```
results/
├── ner_biollm/figures/scores_summary.csv
├── ner_biollm_finetuned/figures/bleu_delta_bootstrap_95ci.csv
error_analysis/annotations/          # human audit, κ summaries
docs/paper/figures/                  # paper figures
```

Seed: `42`. Contamination filter: 14.2% of fine-tuned Mistral graph outputs contain prompt leakage; filtered scores are reported throughout.

---

## Corpus

Section 4.8 (Undesirable Effects) of the KEYTRUDA SmPC (EMA, 2024). 126 French–English segment pairs (~4,400 words; ~35 words/segment; 2–5 adverse-event mentions each). Segment `48_028` excluded.

---

## Repository Layout

| Path | Contents |
|------|----------|
| `pipeline.py`, `systems.py`, `metrics.py` | Core MT + terminology stack |
| `run_pipeline.py`, `evaluate.py`, `rerun_all.sh` | Run systems and metrics |
| `data/` | Corpus, MedDRA build scripts |
| `webapp/` | Lookup UI + Render deploy (Docker) |
| `docs/paper/` | LaTeX paper and figures |
| `error_analysis/` | Annotation study artefacts |
| `tools/` | Plotting, eval matrix, κ analysis, CCR diagnostic, audit pipeline |

---

## Licence

MedDRA data used under non-commercial academic licence via MSSO/UPV/EHU (supervised by Gorka Labaka). MedDRA flat files are **not** distributed with this repository — obtain your own licence at [meddra.org](https://www.meddra.org/).

Code: MIT.

---

## Citation

```bibtex
@inproceedings{kerins-2025-termplanmt,
  title     = {{TermPlanMT}: Graph-Grounded Terminology Planning for {French}--{English} Regulatory Medical Document Translation},
  author    = {Kerins, Darragh Russell},
  year      = {2026},
  institution = {UPV/EHU}
}
```
