# TermPlanMT documentation

| Document | Purpose |
|----------|---------|
| [`paper/MT_Paper.pdf`](paper/MT_Paper.pdf) | Main paper (LaTeX: `paper/main.tex`). |
| [`paper/figures/`](paper/figures/) | Figures committed for PDF build (pipeline, metrics, κ). |
| [`CANONICAL_METRICS.md`](CANONICAL_METRICS.md) | HTM, HRA, CCR, BLEU/chrF definitions. |
| [`RESULTS_INTERPRETATION.md`](RESULTS_INTERPRETATION.md) | How to read committed `scores_summary.csv` files. |
| [`NER_FINETUNING.md`](NER_FINETUNING.md) | QUAERO fine-tuning and NER conditions. |
| [`../webapp/DEPLOY.md`](../webapp/DEPLOY.md) | MedDRA lookup webapp (Render). |

Figures for tables and dashboards live under [`../results/`](../results/) (`ner_biollm/figures/`, `ner_biollm_finetuned/figures/`). Rebuild with `./rerun_all.sh` or `evaluate.py` + `tools/plot_figures.py`.
