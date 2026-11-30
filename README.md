# Adaptive Privacy–Energy Aware Federated Learning for Wearable Health Monitoring

Code for the paper **"An Adaptive Privacy–Energy Aware Federated Transformer Framework for Wearable Health Monitoring: A Self-Adaptive MAPE-K Approach"** (under review).

A MAPE-K controller adapts, for every client and round, the differential-privacy (DP) noise level, update compression, participation and amount of local training. On the server, a two-test filter removes poisoned updates even though honest updates carry DP noise.

## Contents

| File | Purpose |
|---|---|
| `fl_core.py` | Framework: patch-based Time Series Transformer, DP-SGD with per-sample gradients, RDP accounting, MAPE-K controller (adaptive DP budget, top-k compression with error feedback, participation with a starvation guard, adaptive local work), robust two-test filter, energy model, attacks, checkpointing. |
| `experiments.ipynb` | Data loading, tuning and validation-based selection, all experiments (E0–E5), tables and figures. Runs on Google Colab or locally. |
| `requirements.txt` | Python dependencies. |

## Setup

```bash
pip install -r requirements.txt
```

The notebook was run on Google Colab. A GPU helps, but the model is small (73k–77k parameters) and runs on a CPU in up to about 1.5× the time. To run locally, set `ROOT` in the first code cell to a local folder; the Colab Drive mount is skipped automatically.

## Datasets

The datasets are not redistributed here. Please obtain them from their official sources and cite the original papers.

- **MIT-BIH Arrhythmia Database** (PhysioNet): downloaded automatically by the notebook via `wfdb.dl_database('mitdb', ...)`.
- **WESAD**: download `WESAD.zip` from the official dataset page (https://ubicomp.eti.uni-siegen.de/home/datasets/icmi18/) and place it in `ROOT/data/`. The notebook tries the official download link first.

Preprocessing (done in the notebook and cached):
- **WESAD:** wrist ACC (3 axes), BVP, EDA and TEMP resampled to 32 Hz; 30 s windows with 5 s stride; stress vs. non-stress. The 14 subjects S2–S16 (WESAD has no S1 or S12) are clients; S17 is the server's root set.
- **MIT-BIH:** 256-sample beats from lead MLII plus three RR-interval channels; AAMI classes N, S, V, F. Paced records (102, 104, 107, 217) are excluded; records 208 and 232 form the root set.

Each client's data are split by time into 80% training and 20% test.

## Reproducing the results

Run the notebook top to bottom. Every run is saved as a JSON file and skipped when the notebook is run again; an interrupted run resumes from its last checkpoint (saved every 5 rounds) and gives the same result as an uninterrupted one.

| Notebook part | What it produces | Paper |
|---|---|---|
| Section 3, MIT-BIH tuning (2 cells) | learning rate, momentum, class weights (validation split) | Table II |
| Section 3, validation selection | participation mode and filter strictness (WESAD validation split) | Sec. IV |
| E1 | 5 methods × 2 datasets × 3 seeds, ε = 4 | Table III, Fig. 3 |
| E2 | ε ∈ {1, 2, 4, 8}, DP-FedAvg vs. proposed | Fig. 2 |
| E3 | 10–30% malicious clients, label flipping and scaling | Fig. 4 |
| E4 | ablation, without attack and under 20% scaling | Table IV |
| E5 (optional) | Dirichlet label-skew partitions | not in the paper |
| Section 5 | LaTeX table rows, figures (PDF/PNG) | Tables III–IV, Figs. 2–4 |

No setting was chosen using the test sets.

Approximate run times per run (Colab GPU or CPU): WESAD 1–5 min, MIT-BIH 15–45 min. The full set of experiments takes roughly 10–20 hours.

## Main settings

40 rounds, 1 local epoch, batch 64, clipping norm 1.0, δ = 1e-5, top-k fraction 0.02–0.3, battery threshold 20% with a starvation guard after 4 skipped rounds, filter z = 3.5 with a similarity floor of 0.2. WESAD: SGD, lr 0.1. MIT-BIH: SGD, lr 0.03, momentum 0.9, inverse-frequency class weights. Energy follows a FLOP-based model (1 nJ per FLOP) plus transmission energy at 0.8 W.

## License

MIT License (see `LICENSE`).
