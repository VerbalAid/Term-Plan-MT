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


# **Proposed research experiment: Context-aware MedDRA entity linking for French medical adverse events**



Recommended research direction

Supervised NLP + information retrieval



**My recommendation is to isolate one problem: automatically mapping French medical adverse-event mentions to the correct MedDRA concept using contextual representations and a knowledge graph.**

Do not rebuild the entire machine translation system initially. Do not train another LLM. Do not start with a complicated GraphRAG architecture.

Build and evaluate a proper entity-linking system first.

The experiment will compare:

1. Traditional string matching.
2. A linear classification model.
3. Neural embedding-based retrieval.
4. Context-aware neural reranking.

The objective is to establish whether contextual neural representations can improve MedDRA concept identification over conventional terminology matching.

## **1. Research question**

**Primary research question**

Does context-aware entity linking improve the identification of MedDRA concepts in French regulatory medical documents compared with lexical matching and embedding-based retrieval?

**Secondary research questions**

- Does surrounding sentence context improve disambiguation?
- Can the system identify concepts that have not appeared in its labelled training data?
- Does using the MedDRA hierarchy improve concept prediction?
- Can the system recognise when a mention cannot confidently be mapped to MedDRA and abstain rather than hallucinate a concept?

### **Hypotheses**

| ID | Hypothesis                                                                              |
| -- | --------------------------------------------------------------------------------------- |
| H1 | Neural retrieval outperforms exact and fuzzy string matching.                           |
| H2 | Context-aware reranking improves concept identification over embedding retrieval alone. |
| H3 | Ontology hierarchy information improves disambiguation between related concepts.        |
| H4 | Confidence-based abstention reduces incorrect concept assignments.                      |

The primary comparison will be H2: embedding retrieval versus contextual reranking.

## **2. Define the task precisely**

The system receives:

- A French medical phrase.
- Its surrounding sentence.
- The MedDRA terminology database.

It must return:

- A MedDRA concept ID.
- Its corresponding preferred English term.
- Its hierarchical position.
- A confidence score.
- Or an abstention when no sufficiently reliable match exists.

Example:

**Input**

*Le patient a développé une pneumopathie inflammatoire après le traitement.*

**Extracted mention**

French medical mention

`pneumopathie inflammatoire`

**Entity linker**

PREDICTED MEDDRA CONCEPT

**MedDRA ID: [example ID]**

**English label:** Pneumonitis

**Parent concept:** [PT-level concept]

Illustrative output; the actual ID must be determined through annotation and linking.

### **Important ontology decision**

Use the PT (Preferred Term) as the primary clinical concept classification target, and retain the LLT (Lowest Level Term) as the associated lexical form.

Why?

MedDRA distinguishes LLTs, which represent reported expressions and lexical variants, from PTs, which represent distinct medical concepts. Each LLT maps to one PT.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.meddra.org\&sz=32)

MedDRA



This means you can evaluate two things separately:

- Did the system identify the right clinical concept?
- Did it identify the right specific terminology expression?

This is better than treating every LLT synonym as a completely different clinical concept.

## **3. Dataset construction**

This is probably the most important part of the experiment.

Your existing dataset contains 126 segments from one KEYTRUDA SmPC. Keep it as a pilot, but it is insufficient as the sole evaluation dataset.

### **3.1 Data collection**

Collect French and English versions of:

- 30 EMA Summary of Product Characteristics (SmPCs).
- Specifically, Section 4.8: Undesirable Effects.
- 30 different active substances, avoiding closely related product duplicates.

Target dataset:

| Data                          | Target                  |
| ----------------------------- | ----------------------- |
| Documents                     | 30                      |
| French adverse-event mentions | 1,200                   |
| Out-of-scope mentions         | 300                     |
| Languages                     | French                  |
| Ontology                      | MedDRA v28              |
| Concept level                 | PT, with associated LLT |

The 300 out-of-scope examples should include things such as drug names, dosage values, severity grades and numerical measurements.

These examples are important because a real entity linker must know when something is not an adverse-event concept.

### **3.2 Create the gold-standard annotations**

Two annotators independently annotate every mention, followed by adjudication of disagreements.

Each annotation should contain:

| Field                  | Example                    |
| ---------------------- | -------------------------- |
| Document ID            | KEYTRUDA                   |
| Sentence ID            | 48_042                     |
| Start offset           | Character position         |
| End offset             | Character position         |
| French mention         | pneumopathie inflammatoire |
| MedDRA LLT ID          | Licensed terminology ID    |
| MedDRA PT ID           | Licensed terminology ID    |
| English preferred term | Pneumonitis                |
| Ambiguity              | Yes / No                   |
| Out of scope           | Yes / No                   |

Annotation rules:

1. Include the complete adverse-event expression.
2. Include modifiers when they change the clinical concept.
3. Exclude unrelated numerical and dosage information.
4. If the context genuinely supports multiple concepts, annotate the acceptable alternatives or mark the mention as ambiguous.
5. If the phrase has no appropriate MedDRA concept, label it `OUT_OF_SCOPE`.

Measure annotator agreement separately for span boundaries and concept IDs.

### **3.3 Train/test splitting**

Use five-fold grouped cross-validation.

For each fold:

## **30-document split**

20 train

4 validation

6 test

Each document appears in the test set exactly once across the five folds.

Group by active substance, not individual sentence.

This prevents nearly identical product documents from appearing in both training and testing.

The MedDRA vocabulary remains available during all folds. The objective is to test generalisation to new documents, not to hide the ontology from the system.

Also report performance separately for concepts observed and not observed in the labelled training data.

## **4. Implement four competing architectures**

This is the actual experimental core.

All four systems receive the same gold-standard French spans and must predict the same MedDRA concepts.

## **Experiment A — Exact and fuzzy matching**

Traditional baseline

**Purpose:** Establish how far conventional terminology matching can go.

Implementation:

1. Load all French MedDRA LLT labels and synonyms.
2. Normalise Unicode, casing, whitespace and punctuation.
3. Search for exact matches.
4. If no exact match exists, calculate fuzzy similarity using RapidFuzz.
5. Return the best candidate and its parent PT.

Use a configurable similarity threshold, selected on validation data.

**Output:** Ranked terminology candidates.

This is your existing grounding approach, implemented as a reproducible baseline.

## **Experiment B — Linear classification**

Supervised ML baseline

**Purpose:** Test whether contextual embeddings can directly predict MedDRA concepts.

Architecture:

French phrase + sentence context

**Multilingual E5 encoder**

768-dimensional representation

**Linear classification head**

768 → number of training PT classes

**Softmax → predicted PT ID**

Implementation:

- Load `intfloat/multilingual-e5-base`.
- Freeze the encoder initially.
- Extract a 768-dimensional embedding for each mention and its context.
- Train a PyTorch linear layer with cross-entropy loss.
- Use class weighting to account for imbalanced concept frequencies.
- Tune regularisation and training hyperparameters on validation data.

The important limitation: this classifier can only reliably predict classes for which it has learned output weights. Evaluate it on the subset of test concepts seen during training, and report its coverage.

It is not expected to handle unseen PTs as effectively as ontology-based retrieval.

## **Experiment C — Dense embedding retrieval**

Neural information retrieval

**Purpose:** Test whether semantic similarity can identify concepts without learning a separate classifier for every concept.

Architecture:

French phrase + context

**Multilingual E5 encoder**

Query embedding

**Vector search (FAISS)**

Compare against MedDRA concept embeddings

**Top 20 candidate concepts**

Implementation:

1. Load the complete MedDRA LLT vocabulary.
2. Generate an embedding for each French LLT label.
3. Store the embedding alongside the LLT ID and parent PT ID.
4. Generate embeddings for incoming French mentions, including context.
5. Calculate cosine similarity against the stored embeddings.
6. Retrieve the top 20 LLT candidates.
7. Collapse duplicate PT candidates, preserving the best-matching LLT expression.

Use FAISS `IndexFlatIP` with normalised vectors for exact cosine-similarity ranking.

E5 is particularly suitable as a starting point because it supports multilingual representations, including French, and provides a 768-dimensional embedding. Its documented query/passage prefixes should be respected: `query:` for mentions and `passage:` for terminology entries.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

intfloat/multilingual-e5-base at main+1



**Output:** Ranked candidate concepts with similarity scores.

## **Experiment D — Contextual reranking**

Main proposed model

**Purpose:** Determine whether a model that jointly examines the medical mention and candidate concept can resolve ambiguity better than similarity search alone.

This is the main experiment.

Architecture:

French phrase + surrounding context

**E5 retrieval**

Top 20 candidates

**XLM-RoBERTa cross-encoder**

Jointly evaluates each mention-candidate pair

**Candidate relevance scores**

**Best MedDRA PT / abstain**

Implementation:

- Load `FacebookAI/xlm-roberta-base`.
- Add a scalar classification head.
- Fine-tune it to score mention-candidate pairs.
- Use one positive candidate and 19 hard negatives per training example.
- Train with a listwise softmax ranking loss.
- Select the candidate with the highest relevance score.

Each pair contains:

**First input:** the French mention and surrounding context.

**Second input:** the candidate French LLT, French PT and relevant hierarchy labels.

Crucially, the model sees the complete candidate context rather than comparing independent embeddings.

Training loss:

\\[ L=-\log\frac{e^{s\_{\text{positive}}}} {\sum\_{j=1}^{20}e^{s_j}} \\]

Here, \\(s_j\\) is the reranker score for candidate \\(j\\).

Use three random seeds, AdamW, an initial learning rate of \\(2\times10^{-5}\\), maximum sequence length of 256 tokens, and early stopping based on validation MRR. Start with three epochs and adjust only using validation performance.

The XLM-R base model provides a multilingual pretrained starting point; it must still be fine-tuned and evaluated on your medical domain.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face



### **Architecture comparison at a glance**

| Model                | Learns from labelled spans? | Can handle unseen PTs?           |
| -------------------- | --------------------------- | -------------------------------- |
| A. Fuzzy matching    | No                          | Yes, if term is in dictionary    |
| B. Linear classifier | Yes                         | Not directly                     |
| C. Dense retrieval   | No, initially               | Yes, if candidate is represented |
| D. Cross-encoder     | Yes                         | Yes, if candidate is retrieved   |

This comparison is important because you are testing different ways of representing and matching information, rather than simply comparing four different LLMs.

## **5. Implementation specification**

I would implement this in Python and PyTorch.

### **5.1 Software stack**

| Purpose                        | Library                              |
| ------------------------------ | ------------------------------------ |
| Model loading and tokenisation | Hugging Face Transformers            |
| Embedding model                | Sentence Transformers / Transformers |
| Neural training                | PyTorch                              |
| Linear classifier              | PyTorch or scikit-learn              |
| Vector search                  | FAISS                                |
| Fuzzy matching                 | RapidFuzz                            |
| Data processing                | Pandas                               |
| Experiment tracking            | MLflow or Weights & Biases           |
| Evaluation                     | scikit-learn, SciPy                  |
| Ontology storage               | Existing MedDRA graph / CSV index    |

### **5.2 Repository structure**

```
meddra_entity_linking/
│
├── data/
│   ├── raw/
│   ├── annotations/
│   ├── splits/
│   └── processed/
│
├── ontology/
│   ├── parse_meddra.py
│   ├── build_dictionary.py
│   ├── build_hierarchy.py
│   └── concept_index.py
│
├── models/
│   ├── exact_match.py
│   ├── fuzzy_match.py
│   ├── linear_classifier.py
│   ├── bi_encoder.py
│   └── cross_encoder.py
│
├── training/
│   ├── train_classifier.py
│   ├── train_reranker.py
│   └── hard_negatives.py
│
├── evaluation/
│   ├── span_metrics.py
│   ├── linking_metrics.py
│   ├── calibration.py
│   └── error_analysis.py
│
├── experiments/
│   ├── config.yaml
│   └── run_experiment.py
│
└── results/
    ├── predictions/
    ├── metrics/
    └── figures/
```

### **5.3 Ontology preprocessing**

Create a single structured record for each LLT:

```
{    "llt_id": "...",    "llt_fr": "...",    "llt_en": "...",    "pt_id": "...",    "pt_fr": "...",    "pt_en": "...",    "hlt_id": "...",    "hlt_label": "...",    "hlgt_id": "...",    "soc_id": "..."}
```

The French labels are used for matching. The English labels are retrieved after concept identification.

Do not discard ambiguous French labels. Preserve every valid candidate and its associated IDs.

Normalisation should include Unicode normalisation, case folding, whitespace normalisation and consistent hyphen/apostrophe handling. Keep the original text so that you can audit normalisation errors.

### **5.4 Context construction**

Do not give every model the entire document.

Use a consistent local context window:

```
Mention:
pneumopathie inflammatoire

Previous sentence:
...

Current sentence:
Le patient a développé une pneumopathie inflammatoire.

Next sentence:
...
```

The mention should be explicitly marked in the input.

Run a separate context ablation:

- Model input A: mention only.
- Model input B: mention + current sentence.
- Model input C: mention + previous, current and next sentences.

This establishes whether additional context actually helps.

### **5.5 Hard-negative construction**

This is particularly important for training the reranker.

For each gold concept, retrieve its nearest incorrect concepts using the dense retriever.

For example, if the gold concept is pneumonitis, hard negatives might include:

- Interstitial lung disease.
- Pulmonary fibrosis.
- Respiratory failure.
- Other related respiratory concepts.

These are more useful than randomly selecting completely unrelated concepts.

Exclude alternative acceptable labels and ambiguous annotations from negative sampling.

## **6. Evaluation protocol**

This is where you establish whether the new architecture actually works.

Do not rely on BLEU or chrF for this experiment. You are not generating translations. You are identifying concepts.

### **6.1 Primary evaluation metrics**

| Metric                | What it measures                         | Why it matters                            |
| --------------------- | ---------------------------------------- | ----------------------------------------- |
| PT accuracy           | Exact correct PT ID                      | Main concept-linking performance          |
| Macro-F1              | Performance across individual PT classes | Prevents common concepts dominating       |
| Recall\@1             | Correct concept ranked first             | Immediate retrieval accuracy              |
| Recall\@5             | Correct concept in top five              | Candidate retrieval quality               |
| Recall\@20            | Correct concept in top 20                | Whether reranking has a chance to succeed |
| MRR                   | Ranking quality of the correct concept   | Measures candidate ordering               |
| LLT accuracy          | Correct specific terminology expression  | Surface-level terminology precision       |
| Hierarchical accuracy | Correct HLT, HLGT or SOC ancestor        | Measures ontology-level proximity         |

The primary outcome is exact PT accuracy on in-scope, unambiguous gold-standard mentions.

The distinction between Recall\@20 and reranking accuracy is essential:

**A cross-encoder cannot identify the correct concept if the retriever never supplies it as a candidate.**

### **6.2 Out-of-scope detection**

Your system must be able to say:

"I cannot confidently map this mention to MedDRA."

Evaluate:

- Out-of-scope precision and recall.
- Out-of-scope F1.
- AUROC and AUPRC.
- Coverage versus accuracy.

Calibrate thresholds on validation data only.

For example, select the confidence threshold that achieves at least 95% precision on accepted predictions, then measure how much coverage remains.

This is preferable to forcing every French phrase into a MedDRA concept.

### **6.3 End-to-end evaluation**

After evaluating the entity linker using gold-standard spans, run one separate end-to-end experiment.

Pipeline:

\\[ \text{French document} \rightarrow \text{NER} \rightarrow \text{Entity linker} \rightarrow \text{MedDRA ID} \\]

Use the same NER model for all four linkers within each fold.

Measure:

- Exact span precision, recall and F1.
- Exact span + PT concept F1.
- Linking accuracy conditional on a correctly detected span.
- Percentage of documents containing at least one incorrect concept assignment.

This separates failures in NER from failures in entity linking.

### **6.4 Statistical analysis**

For the primary comparison:

- Compare Experiment D against Experiment C and Experiment A.
- Use paired bootstrap resampling by document, with 10,000 resamples.
- Report 95% confidence intervals for absolute performance differences.
- Report the average and variation across the three training seeds.
- Apply multiple-comparison correction to secondary model comparisons.

Do not randomly bootstrap individual mentions as though all mentions were independent. Mentions from the same document are correlated.

## **7. Ablation experiments**

Once all four architectures work, investigate which information actually improves performance.

These experiments are important because otherwise you may develop a more complicated model without knowing why it works.

| Experiment | Modification                      | Question                                    |
| ---------- | --------------------------------- | ------------------------------------------- |
| A1         | Mention only                      | Can the phrase itself identify the concept? |
| A2         | Mention + sentence                | Does immediate context help?                |
| A3         | Mention + three-sentence window   | Does broader context help?                  |
| A4         | Remove hierarchy labels           | Does ontology structure improve ranking?    |
| A5         | Remove PT descriptions            | Do French LLT labels alone suffice?         |
| A6         | Remove hard negatives             | Is hard-negative training beneficial?       |
| A7         | French labels vs bilingual labels | Does additional terminology metadata help?  |

Keep the training split, candidate retrieval settings and evaluation procedure identical.

For each ablation, record the change in exact PT accuracy, Recall\@20 and macro-F1.

### **Error analysis**

Manually inspect 100 errors from the best-performing system, where possible.

Classify them into:

1. Incorrect span boundaries.
2. French synonym not represented in MedDRA.
3. Genuine contextual ambiguity.
4. Closely related but incorrect concept.
5. Missing candidate from retrieval.
6. Out-of-scope term incorrectly linked.
7. Correct PT but incorrect LLT expression.

This gives you a much more useful understanding of system weaknesses than one aggregate metric.

## **8. Expected research outputs**

At the end, you should have five concrete results.

**1. MedDRA-linked French dataset**

Annotated mentions, offsets, concept IDs, ambiguity labels and out-of-scope examples.

**2. Four implemented architectures**

Exact/fuzzy matching, linear classifier, dense retriever and contextual reranker.

**3. Comparative evaluation**

Accuracy, macro-F1, Recall\@K, MRR, calibration and statistical comparisons.

**4. Error analysis and ablations**

Evidence explaining when context, hierarchy and neural retrieval help or fail.

**5. Research paper**

A reproducible study on contextual biomedical entity linking in regulatory medical translation.

## **9. Implementation order**

I would build this in the following sequence. Do not start by implementing all four models simultaneously.

| Stage | Work                                           | Completion criterion                          |
| ----- | ---------------------------------------------- | --------------------------------------------- |
| 1     | Collect documents and annotate gold mentions   | Dataset and annotation guidelines complete    |
| 2     | Parse MedDRA and construct the candidate index | All candidate IDs and relationships validated |
| 3     | Implement exact/fuzzy matching                 | Reproducible baseline                         |
| 4     | Implement E5 retrieval                         | Recall\@1/5/20 available                      |
| 5     | Implement linear classifier                    | Closed-set baseline available                 |
| 6     | Train XLM-R reranker                           | Validation ranking improves over retrieval    |
| 7     | Run five-fold evaluation                       | All test predictions generated                |
| 8     | Run ablations and error analysis               | Main hypotheses tested                        |
| 9     | Write results                                  | Tables, figures and reproducible methodology  |

### **What constitutes a successful experiment?**

Do not define success as simply getting the highest accuracy.

You want evidence that:

- Context improves concept disambiguation.
- Reranking improves on dense retrieval.
- The system retains performance on previously unseen concepts.
- Abstention prevents unreliable assignments.
- The improvement is statistically supported and not driven by one document.

A negative result is still scientifically useful. For example, if E5 retrieval already performs as well as the cross-encoder, you have evidence that the extra architecture may not justify its complexity.

## **10. What I would deliberately leave out**

To keep the research focused, I would not initially implement:

- Another generative LLM.
- GraphRAG.
- Logit boosting.
- Constrained machine translation.
- SAE feature extraction.
- TransformerLens or mechanistic interpretability.
- A full French-to-English translation evaluation.

These are different research problems. They could become subsequent experiments.

The knowledge graph is still useful, but initially as a structured source of terminology, relationships and hierarchy metadata, rather than as an elaborate retrieval-generation system.

**Licensing:** retain your existing academic MedDRA access, verify that it permits the intended processing and sharing, and do not redistribute licensed terminology records or embeddings without permission.

## **11. The central research contribution**

I would frame the paper around this:

## **Context-aware biomedical entity linking**

**Research objective**

Develop and evaluate a context-aware neural entity-linking architecture for mapping French adverse-event mentions to MedDRA concepts in regulatory medical documents.

**Technical contribution**

A comparative evaluation of lexical matching, supervised linear classification, multilingual dense retrieval and cross-encoder reranking, with ontology-aware evaluation and confidence-based abstention.

**Scientific contribution**

Establish whether contextual representations improve medical concept identification beyond lexical similarity, particularly for ambiguous terminology and unseen concepts.

### **My final recommendation**

There is one particularly important architectural insight here.

You originally tried to solve several separate problems with a combination of LLMs, graph retrieval and decoding constraints.

This experiment separates them:

| Layer of the problem      | Research question                                   |
| ------------------------- | --------------------------------------------------- |
| Linguistic representation | Can the model understand the French medical phrase? |
| Information retrieval     | Can it retrieve the correct ontology entry?         |
| Classification            | Can it distinguish closely related concepts?        |
| Ontological reasoning     | Does hierarchical information improve the decision? |
| Reliability               | Does it know when not to make a prediction?         |

That is a much cleaner experiment.

It also gives you a foundation for a second study: using the predicted concept IDs and their associated terminology to improve document-level translation consistency.

**One final distinction:** you are not researching how to make an LLM understand MedDRA. You are researching how to build a reliable, measurable entity-linking system using neural representations and a structured medical ontology.

That is the research direction I would pursue.
