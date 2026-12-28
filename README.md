# Cross-Model and Cross-Dataset Transferability of Host-Constrained Evasion Attacks against ML-Based NIDS

Code, per-record results and reproduction scripts for the study *Cross-Model and Cross-Dataset Transferability of Host-Constrained Evasion Attacks against Machine Learning-Based Network Intrusion Detection Systems*.

The study measures how often adversarial NetFlow records crafted on one detector evade other detectors, within the same dataset (K1) and across datasets with a shared feature schema (K2), when the attacker is limited to host actions (payload padding, extra client packets and added delay) and client-side features are recomputed from those actions. Evasion is decomposed into surrogate coverage, surrogate success and conditional transfer.

## Setup at a glance

| Item | Value |
| --- | --- |
| Datasets | NF-UNSW-NB15-v2, NF-CSE-CIC-IDS2018-v2, NF-ToN-IoT-v2 (University of Queensland NetFlow v2 releases); 38 features used |
| Detectors | XGBoost, Random Forest, MLP, 1D-CNN (supervised); autoencoder evaluated on clean data only |
| Surrogates | MLP, 1D-CNN, MLP+1D-CNN ensemble (averaged logits) |
| Attacks | Action-space CPGD with ε ∈ {0.2, 0.5, 1.0, 2.0}; feature-space PGD with L∞ ∈ {0.05, 0.10, 0.20} and an unbounded [0, 1] reference |
| Seeds | 42–51 (each seed resamples the data, rebuilds the split, retrains all models and redraws the attacked flows) |
| Records | 10,800 (135 per attack setting and seed; 8,640 with a supervised target) |

## Repository layout

| Path | Contents |
| --- | --- |
| `code/` | Experiment code. `prepare_data.py` samples the datasets; `common.py` holds paths, preprocessing and the split; `train_trees.py`, `train_nn.py`, `nn_utils.py` train the detectors; `action_space.py` defines the host actions and the feature map Φ; `attack_action.py` implements action-space CPGD and feature-space PGD; `attack_sweep.py` runs all attacks for one seed; `eval_trees_sweep.py` evaluates the tree targets; `leakage_bootstrap.py` runs the exact-duplicate leakage check and the two-level bootstrap |
| `results/sweep_all_records.csv` | All 10,800 attack records with counts and rates (per-flow masks omitted) |
| `results/leakage_bootstrap/` | Outputs of `leakage_bootstrap.py`: duplicate shares, clean and transfer metrics with and without exact duplicates, bootstrap confidence intervals, consistency checks and run log |
| `tables/` | All result tables as CSV (caption on the first line) |
| `figures/` | Figures 1–3 |
| `scripts/` | Verification scripts: `verify_from_records.py` recomputes the main aggregates from the records file; `stats_from_seed_values.py` recomputes confidence intervals and the paired tests; `make_figures.py` draws the figures; `verify_seed42.py` checks the single-seed comparison against `data/action_records_rates_seed42.csv` |

## Checking the reported numbers

```bash
pip install -r requirements.txt
cd scripts
python verify_from_records.py ../results/sweep_all_records.csv
python stats_from_seed_values.py
```

## Full reproduction

1. Download the three NetFlow v2 parquet files and place them in `<BASE>/data/` as `NF-UNSW-NB15-V2.parquet`, `NF-ToN-IoT-V2.parquet` and `NF-CSE-CIC-IDS2018-V2.parquet`.
2. Set `BASE` in `code/common.py` to your working folder and run from `code/`:

```bash
for s in $(seq 42 51); do
  export PILOT_SEED=$s
  python prepare_data.py && python train_trees.py && python train_nn.py
  python attack_sweep.py && python eval_trees_sweep.py
done
python leakage_bootstrap.py          # seeds 42-51, all methods, B = 2000
```

Tree models and neural models are trained and evaluated in separate processes to avoid an OpenMP conflict between PyTorch and XGBoost on macOS.

## Notes on the attack model

Φ is an approximate, feature-level model: it recomputes client-side NetFlow features from the host actions and holds server-side features, TCP flags and retransmissions fixed. Adversarial flows were not regenerated or replayed at packet level. Known approximations (smooth packet-length updates and non-integer packet counts after re-projection) are documented in the paper's limitations.

## Not yet included

Scripts for the summary tables, the ensemble-objective check and the autoencoder threshold check, and the exact package versions, will be added.
