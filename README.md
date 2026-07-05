# When Does the Adjective Shape the Noun?

Analysis code accompanying the thesis *When Does the Adjective Shape the Noun? Tracking Semantic Composition with Language Model Embeddings and MEG*.

## Layout

File names are prefixed with the number of the thesis section in which the corresponding analysis is discussed:

- `271a_pipeline_validation` — encoding-pipeline validation
- `271b_all_words_source_native` — all-words source-space encoding
- `272_adj_impact` — adjective impact on noun representation
- `273_adj_impact_source_native` — adjective impact in source space

Each analysis follows the same four-part pattern:

- `*_generate_dataset.py` — builds the model-embedding dataset
- `*.py` — runs the analysis
- `*_plot.py` — visualizes the results
- `*_run.sh` — SLURM utility to run it on a cluster

Shared helpers: `load_session_data.py`, `sentence_sampling_methods.py`, `model_utils.py`, and `plot_utils.py`.

## Data

The analyses require the MEG narrative-comprehension dataset from:

> Armeni, K., Güçlü, U., Van Gerven, M., & Schoffelen, J.-M. (2022). A 10-hour within-participant magnetoencephalography narrative dataset to test models of language comprehension. *Scientific Data*, 9(1), 278. https://doi.org/10.1038/s41597-022-01382-7
