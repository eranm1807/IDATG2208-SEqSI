# Architecture or Augmentation? Reproducing Affine-Invariant CNNs for Photometric Robustness

Portfolio project in IDATG2208 Machine Learning (NTNU, autumn 2026), project 8. Scaled-down reproduction of Messaoudi et al., *Designing Affine-Invariant Neural Networks for Photometric Corruption Robustness and Generalization* (ICLR 2026), on CIFAR-10 and Fashion-MNIST.

## One-command run

```bash
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` trains and evaluates all 118 models and then produces every figure (`results/figures/*.pdf`), every LaTeX table (`results/tables/*.tex`) and a text summary (`results/summary.md`). Each finished run is stored as `results/runs/<name>.json` and is skipped when the script is started again, so an interrupted run can simply be resumed.

The run files used in the report are included in `results/runs/`, so `python analysis.py --runs results/runs --out results` reproduces every figure and table of the report in a few seconds without any training. Because finished runs are skipped, delete `results/runs/` first to retrain all models from scratch.

`python extra_tests.py` prints the remaining numbers of the report that are not in a generated table: the controlled clipping-versus-ramp experiment of Section 5, the interaction tests of the ablation, the paired test of SEqSI + aug. against Standard + aug., and the runs whose temperature fit failed.

The experiment groups can also be run separately:

```bash
python run_experiments.py --groups E
python run_experiments.py --groups D_main D_depth D_bn
python run_experiments.py --groups B A
python analysis.py --runs results/runs --out results
```

## Google Colab

All results in the report were produced in Google Colab on a single Tesla T4 GPU. To run there, upload the three `.py` files, select a GPU runtime and run:

```python
import run_experiments as RE, analysis as AN
RE.run_groups(['all'], out_dir='results', data_root='./data')
AN.make_all(run_dir='results/runs', out_dir='results')
```

## Files

| File | Content |
|---|---|
| `seqsi_lib.py` | Models (Standard, SEq, SI, SEqSI), data loading, training, photometric shifts, corruptions, CIFAR-10-C, calibration and evaluation |
| `run_experiments.py` | All experiment configurations and the resumable runner |
| `analysis.py` | Figures, tables, confidence intervals and significance tests |
| `extra_tests.py` | Numbers of the controlled experiment and the additional paired tests reported in the text |
| `run_all.sh` | One-command script |
| `results/` | Results used in the report: per-run files (`runs/`), summary, tables and figures |

## Experiments

| Group | Runs | Content |
|---|---|---|
| `E` | 2 | Standard vs. SEqSI on CIFAR-10, seed 0 |
| `D_main` | 20 | Standard vs. SEqSI on CIFAR-10 and Fashion-MNIST, seeds 0–4 |
| `D_depth` | 24 | 1 and 3 convolutions per stage, seeds 0–2 |
| `D_bn` | 24 | Standard batch normalisation and bias-free scale normalisation, seeds 0–2 |
| `B` | 20 | Standard CNN with photometric augmentation, and with per-image standardisation, seeds 0–4 |
| `A` | 30 | SEqSI + augmentation, and the ablations SEq and SI, seeds 0–4 |

Group `E` is a subset of `D_main`, so the total is 118 unique runs. Calibration and the failure analysis are part of the evaluation of every run.

## Reproducibility

- Fixed seeds (`seed` in each configuration), deterministic cuDNN and a fixed validation split of 5,000 training images (`split_seed=0`). The test set is used only for the final evaluation.
- CIFAR-10 and Fashion-MNIST are downloaded automatically via torchvision, and the required CIFAR-10-C files from Zenodo (record 2535967).
- Compute: the GPU type and the training and evaluation time are stored in every run file and summarised in `results/tables/compute.tex` (5.8 GPU hours of training in total on a Tesla T4).
