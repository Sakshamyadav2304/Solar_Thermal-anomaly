# Deep Learning Based Automated Defect and Thermal Anomaly Detection for Solar Panels

This project classifies infrared (IR) images of solar photovoltaic (PV) modules into healthy vs. faulty (binary) and into 12 classes (healthy plus 11 fault types).
It reproduces the image-based baselines of Hwang et al. [1] and Abdelsattar et al. [2], then benchmarks ten CNNs under a near-duplicate-aware 70/15/15 split with a locked test set.
It also includes a 3-protocol leakage study, preprocessing tests, Grad-CAM heat maps, ONNX CPU latency timings, and a single-image Streamlit demo.

## Main Results

Locked group-aware test set (3,000 images), mean ± SD across seeds 42, 43, and 44 (`results/tables/benchmark_binary.csv` and `results/tables/benchmark_multiclass.csv`):

| Model | Params (M) | Binary Test Macro-F1 | 12-Class Test Macro-F1 |
|---|---|---|---|
| `small_cnn` | 0.39 | 0.848 ± 0.004 | 0.345 ± 0.017 |
| `alexnet` | 57.00 | 0.901 ± 0.004 | 0.474 ± 0.004 |
| `vgg11` | 128.77 | 0.938 ± 0.002 | 0.608 ± 0.003 |
| `resnet18` | 11.17 | 0.940 ± 0.003 | 0.655 ± 0.005 |
| `densenet121` | 6.95 | 0.949 ± 0.004 | 0.675 ± 0.008 |
| `inception_v3` | 21.79 | 0.940 ± 0.005 | 0.626 ± 0.018 |
| `mobilenet_v2` | 2.23 | 0.940 ± 0.005 | 0.649 ± 0.008 |
| `legacy_xception` | 20.81 | 0.952 ± 0.001 | 0.676 ± 0.001 |
| `squeezenet1_1` | 0.72 | 0.906 ± 0.004 | 0.533 ± 0.027 |
| `efficientnet_b0` | 4.01 | 0.951 ± 0.002 | 0.687 ± 0.014 |

Key findings from `results/tables/`:
- **Bootstrap 95% CIs (`bootstrap_ci.csv`, 5,000 paired resamples):** Binary macro-F1 CIs overlap for `legacy_xception` (`[0.9451, 0.9589]`), `efficientnet_b0` (`[0.9438, 0.9573]`), and `densenet121` (`[0.9418, 0.9556]`). On 12-class, `efficientnet_b0` gets `[0.6629, 0.7083]` macro-F1 and `[0.7803, 0.8056]` accuracy.
- **CPU efficiency (`efficiency.csv`):** `efficientnet_b0` exports to `16.03 MB` ONNX (`16.08 MB` 12-class) and runs in `3.66 ms` median per image (`3.58 ms` 12-class) on an Intel Core Ultra 7 155H CPU, compared to `83.16 MB` and `12.95 ms` for binary `legacy_xception`.
- **Leakage study (`leakage_study.csv`):** Removing near-duplicate leakage drops binary accuracy by `0.0043` (`small_cnn`), `0.0052` (`mobilenet_v2`), and `0.0025` (`efficientnet_b0`).
- **12-class confusions (`class12_confused_pairs_efficientnet_b0_test.csv`):** Top error pairs are `Soiling -> Cell-Multi` (20.0%), `Cell-Multi -> Cell` (16.1%), `Cell-Multi -> Vegetation` (15.0%), and `Offline-Module -> No-Anomaly` (14.0%).
- **Preprocessing (`preprocessing_comparison.csv`):** Validation macro-F1 on binary `efficientnet_b0` is `0.953 ± 0.003` (none), `0.953 ± 0.002` (gamma 2.0), and `0.944 ± 0.001` (CLAHE). Seed-42 test macro-F1 is `0.9507` (none, the benchmark run itself) and `0.9483` (gamma 2.0, a separately trained model).

## Dataset

This project uses **InfraredSolarModules** by Raptor Maps [3] (`https://github.com/RaptorMaps/InfraredSolarModules`, MIT licence).
It contains 20,000 grayscale IR images (24 x 40 pixels) across 12 classes, without temperature values:

- Normal (10,000): `No-Anomaly`
- Cell defects: `Cell` (1,877), `Cell-Multi` (1,288), `Cracking` (940)
- Diode and module faults: `Diode` (1,499), `Diode-Multi` (175), `Offline-Module` (827)
- Hot spots: `Hot-Spot` (249), `Hot-Spot-Multi` (246)
- Environmental effects: `Shadowing` (1,056), `Soiling` (204), `Vegetation` (1,639)

Download and extract the dataset into `data/raw/`:

```powershell
New-Item -ItemType Directory -Force data\raw\download
Invoke-WebRequest https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip -OutFile data\raw\download\2020-02-14_InfraredSolarModules.zip
Expand-Archive data\raw\download\2020-02-14_InfraredSolarModules.zip -DestinationPath data\raw
```

## Method in Short

1. **Near-duplicate grouping and splits:** Each image gets a 64-bit pHash; within-class pairs with Hamming distance `d <= 4` are joined by union-find into 19,855 groups. A 20-fold `StratifiedGroupKFold` (`seed=42`) builds the group-aware 70/15/15 split (`13,999 / 3,001 / 3,000` images, 0 crossing groups). Random 70/15/15 and 80/20 splits are also generated for the leakage study.
2. **Preprocessing and augmentation:** Images are resized to `96x160` (bilinear) and normalized with `(0.449, 0.226)`. Training applies random horizontal/vertical flips, 10-degree rotation, and 0.2 brightness jitter.
3. **Training protocol:** All models use `AdamW` (`weight_decay=1e-4`), cosine LR decay over 15 epochs, batch size 64, inverse-frequency class-weighted cross-entropy, and early stopping on validation `macro-F1` (patience 5). Pretrained models adapt their first conv layer to 1 channel by summing RGB weights and train two-stage (3 epochs head-only, then all layers). Learning rates (`1e-3`, `3e-4`, `1e-4`) are picked on validation (seed 42), then evaluated across seeds `42, 43, 44` on the locked test set.
4. **Baselines:** Reproduces the 2x2-kernel CNN and 5 intensity-statistic XGBoost features of [1], and the 224x224 MobileNetV2 80/20 setup of [2].

## Setup (Windows, PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/xpu
pip install -r requirements.txt
```

Use `.../whl/cpu` if you do not have an Intel Arc GPU. Benchmark runs in `runs/` were trained on Kaggle 2 x T4 GPUs (`kaggle_run.ipynb`).

## How to Run

1. **Audit data, compute pHash groups, and generate splits** (already saved in `data/splits/`):
   ```powershell
   python codes/prepare_data.py
   ```

2. **Run training stages** (use `kaggle_run.ipynb` on GPU for all 145 runs):
   ```powershell
   python codes/train.py --stage tune,final,leakage,preproc,preproc_test
   ```
   Base-paper reproductions (`[1]` and `[2]`):
   ```powershell
   python codes/train.py --model hwang_cnn --train_split paper_train --val_split paper_val --lr 1e-3 --batch_size 32 --epochs 30 --patience 30 --paper_setup --preprocess gamma --run_name hwang_cnn_binary_paper_train_gamma_s42
   python codes/train.py --model hwang_cnn --train_split paper_train --val_split paper_val --lr 1e-3 --batch_size 32 --epochs 30 --patience 30 --paper_setup --preprocess none --run_name hwang_cnn_binary_paper_train_none_s42
   python codes/train.py --model xgb_hwang --train_split paper_train --val_split paper_val --run_name xgb_hwang_binary_paper_train_s42
   python codes/train.py --model mobilenet_v2 --train_split paper_train --val_split paper_val --pretrained --paper_setup --size 224x224 --batch_size 16 --epochs 25 --early_stop_on val_loss --patience 3 --run_name mobilenet_v2_binary_paper_train_none_pt_s42
   ```

3. **Export ONNX timings, Grad-CAM grids, tables, and charts** from `runs/`:
   ```powershell
   python codes/eval_and_export.py --onnx bench_legacy_xception_binary_s42,bench_efficientnet_b0_binary_s42,bench_densenet121_binary_s42,bench_efficientnet_b0_multi_s42,bench_legacy_xception_multi_s42,bench_densenet121_multi_s42
   python codes/eval_and_export.py --gradcam bench_efficientnet_b0_multi_s42
   python codes/eval_and_export.py
   ```

4. **Run single-image CLI prediction with Grad-CAM output:**
   ```powershell
   python codes/predict.py --run bench_efficientnet_b0_multi_s42 --images data\raw\InfraredSolarModules\images\1020.jpg data\raw\InfraredSolarModules\images\6722.jpg data\raw\InfraredSolarModules\images\8366.jpg
   ```

## Demo

`runs/` is excluded from git, so if you want to run the single-image CLI or Streamlit demo on a fresh clone, train one `EfficientNet-B0` model first (and optionally export ONNX):

```powershell
python codes/train.py --model efficientnet_b0 --task multi --lr 1e-3 --seed 42 --pretrained --two_stage --eval_test --run_name bench_efficientnet_b0_multi_s42
python codes/eval_and_export.py --onnx bench_efficientnet_b0_multi_s42
streamlit run codes/dashboard.py
```

Note: the `--onnx` command re-times the model and overwrites `results/tables/efficiency.csv`, so restore the saved timing results afterwards with `git checkout -- results/tables/efficiency.csv`.

## Project Structure

```text
.streamlit/
  config.toml                  local Streamlit settings
codes/
  prepare_data.py              dataset audit, pHash grouping, splits, leakage check
  train.py                     dataset loader, CNNs, XGBoost baseline, stage runner
  eval_and_export.py           result tables, bootstrap CIs, charts, Grad-CAM, ONNX export
  predict.py                   single-image CLI prediction with Grad-CAM output
  dashboard.py                 single-image Streamlit demo (top-3 classes + Grad-CAM)
data/
  splits/                      group_*, random_*, paper_* CSVs and near_duplicate_groups.csv
results/
  tables/                      CSV summary tables including bootstrap_ci.csv
  figures/                     PNG plots, confusion matrices, Grad-CAM and block diagrams
kaggle_run.ipynb               Kaggle GPU training notebook
requirements.txt               pinned Python package versions
README.md
```

`data/raw/` and `runs/` are excluded via `.gitignore`.

## Limitations

- **Single dataset:** The test set is held out, but all images come from one dataset; generalization to other plants and IR cameras is not tested.
- **Tiny images and no temperatures:** At 24 x 40 pixels without temperature values, classes like `Soiling`, `Cell` and `Cell-Multi` look similar, and the temperature branches of [1] could not be implemented.
- **Base-paper differences:** Data from [1] and [2] are not public and several hyperparameters are missing, so reproductions follow documented choices rather than exact 1-to-1 runs.
- **Qualitative Grad-CAM:** Checked visually on 36 test images of one run (`5x3` last-conv grid), without ground-truth fault masks.
- **Machine-specific CPU timing:** ONNX Runtime latency was measured on one laptop CPU and varies across runs.
- **15-epoch budget:** 32 of 60 final runs reached their best validation macro-F1 at epoch 15, so longer training may change scores.
- **Classification only:** Evaluates pre-cropped single-module images rather than locating modules in full-plant orthomosaics.

## Credits

Major Project-1, B.Tech ECE, JIIT Noida, under the guidance of Dr. Bhawna Gupta.
Dataset credit: Raptor Maps, `InfraredSolarModules` [3], MIT licence.

## References

[1] H. P.-C. Hwang, C. C.-Y. Ku, and J. C.-C. Chan, "Detection of malfunctioning photovoltaic modules based on machine learning algorithms," IEEE Access, vol. 9, pp. 37210-37219, 2021.
[2] M. Abdelsattar, A. Abdelmoety, M. A. Ismeil, and A. Emad-Eldeen, "Automated defect detection in solar cell images using deep learning algorithms," IEEE Access, vol. 13, pp. 4136-4157, 2025.
[3] Raptor Maps, "InfraredSolarModules: Infrared solar module dataset," GitHub repository, 2020.
