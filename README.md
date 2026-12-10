# Robust Wearable Activity Recognition with Multi-Timescale Spiking Networks

Code for our CS 525 Brain-Inspired Computing project testing whether heterogeneous membrane time constants in a spiking LIF reservoir improve robustness to missing sensor readings on the UCI HAR dataset.

## Project Structure

- `src/data/`: UCI HAR inertial signal loader, participant-separated train/val/test splits, and dropout mask generation
- `src/baselines/`: Window feature classifier and non-spiking leaky ESN baseline
- `src/spiking/`: Leaky integrate-and-fire (LIF) reservoir (homogeneous vs. heterogeneous time constants) and linear ridge readout
- `src/evaluation/`: Accuracy/Macro-F1 metrics and matplotlib plotting functions
- `scripts/`: Scripts for data prep, runtime pilot, validation tuning (seed 0), 20-seed evaluation (seeds 1 to 20), and plots
- `results/`: Saved JSON experiment logs and generated plots
- `final_paper/`: Final 20-seed paper LaTeX source (`final_paper/main_final.tex`), figures, and compiled PDF
- `draft/`: Earlier TA review draft (5-seed version)

## Setup and Running

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline steps in order:

```bash
python3 scripts/prepare_data.py
python3 scripts/pilot_runtime.py
python3 scripts/tune_hyperparams.py
python3 scripts/run_experiments.py
python3 scripts/make_plots.py
```

Hyperparameters are tuned on validation subjects at seed 0, and final evaluation runs across 20 held-out seeds (`1` to `20`). Output metrics and figures are saved under `results/`.

## Summary of Results (20 Held-Out Seeds, Mean Test Macro-F1)

The single-axis channel loss row reports the mean across all nine single-channel dropout conditions.

| Missing Data Condition | Heterogeneous LIF | Homogeneous LIF | Non-Spiking ESN | Feature Classifier |
| :--- | :---: | :---: | :---: | :---: |
| 0% (Clean) | 93.33% | 93.77% | 92.63% | 88.19% |
| 10% Gap | 92.62% | 92.88% | 92.24% | 80.39% |
| 20% Gap | 90.81% | 88.42% | 87.67% | 70.08% |
| 30% Gap | 85.17% | 80.35% | 76.81% | 56.92% |
| 40% Gap | 74.55% | 69.46% | 63.35% | 45.26% |
| Single-Axis Channel Loss (9-Axis Mean) | 84.90% | 85.30% | 86.02% | 69.83% |

## References

1. UCI HAR Dataset: https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones
2. Li et al. (2023), *Efficient human activity recognition with spatio-temporal spiking neural networks*, Frontiers in Neuroscience.
3. Perez-Nieves et al. (2021), *Neural heterogeneity promotes robust learning*, Nature Communications.
4. Agrawal et al. (2026), *A Spiking Heterogeneous Harmonic Resonate-and-Fire State Space Model for Time Series*, PMLR.
