# Clustering code

`notebooks/` preserves all existing clustering work and its neighboring helper modules/runners.
`notebooks/cluster_label/` contains the Groq labeling notebook and language/review utilities.
`notebooks/legacy/` holds the older notebook previously mixed with summarized data.

Results and caches live under `Experiments/Clustering/`. The notebooks locate the project root automatically from the current directory or `NEWS_PROJECT_ROOT`.
Historical outputs were retained; updated paths have been syntax checked but the expensive workflows have not been rerun.

The PRD's separate `main.py`, `cluster.py`, `eval_cluster.py`, `label_cluster.py`, `utils.py` and `config.json` are not yet extracted from these notebooks. See `Docs/PRD_STATUS.md` for the remaining implementation work.
