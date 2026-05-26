# Error analysis (paper artefacts)

Committed files support Section~7 of the paper and inter-annotator agreement tables.
Regenerate plots with `tools/inter_annotator_kappa.py` (outputs under `docs/paper/figures/` if you pass `--out-png` paths, or default under `error_analysis/annotations/`).

## Annotations (`annotations/`)

| File | Description |
|------|-------------|
| `audit_annotated.csv` | LLM-assisted audit labels (9 segments; register, patterns, best system). |
| `system_pattern_annotations_Darragh.csv` | Annotator D — register/pattern labels and notes. |
| `system_pattern_annotations_N.csv` | Annotator N — register/pattern labels and notes. |
| `adjudication_decision_table.csv` | Tie-breaking rules and adjudicated `best_system`. |
| `best_system_agreement.csv` | Per-segment raw/adjudicated choices and agreement flags. |

## Core analysis CSVs

| File | Description |
|------|-------------|
| `ambiguous_grounding_report.csv` | Ambiguous French keys in Neo4j (7,679 keys). |
| `ambiguous_spans_top10.csv` / `.md` | Top ambiguous NER spans (e.g.\ segment 48\_042). |
| `audit_summary.txt`, `taxonomy.txt` | Summaries from `tools/audit_pipeline.py`. |
| `expert_eval.csv` | Expert ranking pilot (25 segments). |
| `unified_eval.csv` | Unified expert eval (30 segments, GPT-4o persona). |
| `unified_eval_report.txt` | Synthesis of unified eval. |

## Regenerate inter-annotator agreement

```bash
PYTHONPATH=. python tools/inter_annotator_kappa.py
PYTHONPATH=. python tools/resolve_annotation_ties.py   # after editing D’s sheet
```

Optional: copy `best_system_overall.png` to `docs/paper/figures/` for LaTeX.

## Regenerate audit sample (optional)

Requires `OPENAI_API_KEY` and pipeline JSONLs:

```bash
PYTHONPATH=. python tools/audit_pipeline.py
```

## Regenerate expert eval (optional)

```bash
PYTHONPATH=. python tools/eval_pipeline.py --segments 30 --seed 42 \
  --use-ids error_analysis/annotations/audit_annotated.csv \
  --systems s1,s2,s3,s3ft,s5b,s5ft,s6 \
  --out-csv error_analysis/unified_eval.csv \
  --out-report error_analysis/unified_eval_report.txt
```

Or: `PYTHONPATH=. python tools/unified_eval.py`
