# Tools

| Script | Purpose |
|--------|---------|
| `plot_figures.py` | Per-condition metric plots → `results/*/figures/` |
| `plot_cross_ner_dashboard.py` | Cross-NER comparison dashboard |
| `run_eval_plot_matrix.py` | `evaluate.py` + `plot_figures.py` for each NER profile (`rerun_all.sh`) |
| `eval_pipeline.py` | GPT-4o expert evaluation pipeline |
| `unified_eval.py` | Wrapper: expert eval on audit segments |
| `inter_annotator_kappa.py` | κ and best-system agreement plots |
| `audit_pipeline.py` | LLM-assisted error audit |
| `ccr_diagnostic.py` | CCR breakdown diagnostic |
| `resolve_annotation_ties.py` | Adjudicate annotation ties |
| `count_quaero_brat_sentences.py` | QUAERO corpus stats |

Core MT entry points stay at repo root: `run_pipeline.py`, `evaluate.py`, `pipeline.py`, `systems.py`, `metrics.py`.
