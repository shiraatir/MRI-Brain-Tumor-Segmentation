# MRI Brain Tumor Segmentation

Binary whole-tumor segmentation from multimodal brain MRI using a classical image-processing baseline and a 2D U-Net.

## Course

**Course:** Magnetic Resonance Imaging  
**Course number:** 361.2.6501  
**Project:** Final Project

## Authors

- Shira Atir — 209166701
- Roni Dvir — 206628646

## Repository

https://github.com/shiraatir/MRI-Brain-Tumor-Segmentation

## Project Overview

The objective of this project is to perform binary whole-tumor segmentation from four MRI channels of the BraTS 2020 dataset.

Each MRI slice contains four imaging channels, and the output is a binary mask:

- `0` — background or non-tumor tissue
- `1` — whole tumor

Two approaches were compared:

1. A classical image-processing baseline based on robust intensity anomaly detection.
2. A compact 2D U-Net trained for supervised binary segmentation.

All model selection and parameter tuning were performed using the training and validation sets. The test set was used only once for the final evaluation.

## Dataset

The project uses the BraTS 2020 training dataset.

Each H5 slice contains:

- MRI image shape: `(240, 240, 4)`
- Segmentation-mask shape: `(240, 240, 3)`
- Binary whole-tumor mask: union of the three tumor-mask channels

The MRI channel mapping was confirmed by the course staff and is:

* `Channel 0` — FLAIR
* `Channel 1` — T1
* `Channel 2` — contrast-enhanced T1 (T1ce)
* `Channel 3` — T2

All four MRI modalities are used as input to both segmentation approaches.

### Dataset Size

- Total patient volumes: `369`
- Total MRI slices: `57,195`
- Slices per volume: `155`

### Patient-Level Split

The split was performed at the patient-volume level to prevent slices from the same patient from appearing in different data subsets.

| Split | Patient volumes | Slices |
|---|---:|---:|
| Train | 258 | 39,990 |
| Validation | 55 | 8,525 |
| Test | 56 | 8,680 |

A fixed random seed of `42` was used for reproducibility.

## Classical Baseline

The classical baseline identifies intensity outliers that may correspond to abnormal tumor tissue.

The pipeline consists of:

1. Background removal using the nonzero brain region.
2. Robust normalization of each MRI channel using the median and median absolute deviation.
3. Calculation of an anomaly score for every pixel and channel.
4. Maximum-score aggregation across the four channels.
5. Binary thresholding.
6. Morphological opening and closing.
7. Removal of small connected components.

### Selected Baseline Configuration

| Parameter | Value |
|---|---:|
| Channel aggregation | Maximum |
| Anomaly threshold | 3.0 |
| Minimum component size | 50 pixels |
| Opening iterations | 1 |
| Closing iterations | 2 |

The baseline configuration was selected using the validation set only.

## U-Net Model

The proposed model is a compact 2D U-Net.

### Architecture

- Input channels: `4`
- Output channels: `1`
- Base channels: `16`
- Encoder channels: `16 → 32 → 64 → 128`
- Bottleneck channels: `256`
- Decoder with skip connections
- Group Normalization
- Binary output logits followed by a sigmoid function

### Training Configuration

| Parameter | Value |
|---|---:|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 8 |
| Epochs | 10 |
| Loss | Binary Cross-Entropy + Dice Loss |
| Random seed | 42 |
| Gradient clipping | 1.0 |
| Best checkpoint | Epoch 7 |
| Selected probability threshold | 0.30 |

The best checkpoint was selected according to the mean patient-volume Dice score on the validation set.

The probability threshold was also tuned using the validation set only.

## Validation Results

### Classical Baseline

- Mean Dice: `0.2472`
- Mean IoU: `0.1486`

### U-Net

- Mean Dice at threshold 0.30: `0.8862`
- Mean IoU at threshold 0.30: `0.8044`

## Final Test Results

Metrics were calculated separately for each complete patient volume.

| Method | Mean Dice | Std. Dice | Median Dice | Mean IoU | Std. IoU | Median IoU |
|---|---:|---:|---:|---:|---:|---:|
| Classical baseline | 0.2425 | 0.1319 | 0.2536 | 0.1444 | 0.0875 | 0.1452 |
| U-Net | **0.8702** | 0.1162 | **0.9099** | **0.7845** | 0.1433 | **0.8347** |

Patient-wise correlations between the two methods:

- Dice Pearson correlation: `r = 0.5712`
- IoU Pearson correlation: `r = 0.5726`

The U-Net outperformed the classical baseline for every test patient volume.

## Project Structure

```text
MRI_Final_Project/
├── data/
│   └── BraTS H5 files or a symbolic link to the dataset
├── notebooks/
├── results/
│   ├── checkpoints/
│   ├── figures/
│   ├── logs/
│   └── tables/
├── scripts/
│   ├── create_splits.py
│   ├── train_unet.py
│   ├── tune_unet_threshold.py
│   ├── evaluate_test_set.py
│   ├── plot_test_results.py
│   ├── select_qualitative_examples.py
│   └── create_qualitative_examples.py
├── src/
│   ├── baseline.py
│   ├── data_loading.py
│   ├── dataset.py
│   ├── losses.py
│   ├── metrics.py
│   ├── training.py
│   └── unet.py
├── tests/
├── README.md
└── requirements.txt

## Data Setup

The medical dataset is not included in this repository.

The project expects the H5 slice files to be accessible through the relative project path:

```text
data/
```

The `data` path may be either:

- A local directory containing the H5 files.
- A symbolic link to the directory containing the BraTS H5 files.

Example:

```bash
ln -s /path/to/BraTS2020_training_data/content/data data
```

Do not upload medical images or H5 files to GitHub.

## Installation

Create or activate a Python environment and install the required packages:

```bash
pip install -r requirements.txt
```

A CUDA-compatible GPU is recommended for U-Net training. Dataset inspection, baseline evaluation, plotting, and most tests can also run on CPU.

## Reproducing the Experiment

Run all commands from the project root.

### 1. Inspect and verify the dataset

```bash
python -m scripts.inspect_dataset_structure
python -m scripts.verify_metadata
python -m scripts.check_data
```

### 2. Create the patient-level data split

```bash
python -m scripts.create_splits
```

### 3. Tune the classical baseline

```bash
python -m scripts.compare_baseline_thresholds
python -m scripts.tune_baseline_threshold
```

### 4. Train the U-Net

```bash
python -u -m scripts.train_unet \
    --device cuda \
    --epochs 10 \
    --batch-size 8 \
    --base-channels 16 \
    --num-workers 4
```

### 5. Tune the U-Net probability threshold

```bash
python -u -m scripts.tune_unet_threshold
python -m scripts.plot_unet_threshold_tuning
```

### 6. Run the final test evaluation

The test set should be evaluated only after all model configurations have been selected and locked using the validation set.

```bash
python -u -m scripts.evaluate_test_set
```

### 7. Generate quantitative result figures

```bash
python -m scripts.plot_test_results
```

### 8. Generate qualitative examples

```bash
python -m scripts.select_qualitative_examples
python -u -m scripts.create_qualitative_examples
```

## Testing

Compile all Python files:

```bash
python -m compileall src scripts tests
```

The files in the `tests` directory are standalone test scripts. Run all of them from the project root:

```bash
set -e

for file in tests/test_*.py; do
    module="${file%.py}"
    module="${module//\//.}"
    python -m "$module"
done
```

A successful run completes all test scripts without an exception.

## Generated Outputs

Important result files include:

```text
results/tables/volume_data_split.csv
results/tables/selected_baseline_configuration.json
results/tables/selected_unet_configuration.json
results/tables/test_model_comparison_by_volume.csv
results/tables/test_model_summary.csv
results/tables/test_model_correlations.csv
results/tables/qualitative_example_selection.csv
results/tables/qualitative_example_slices.csv
results/logs/unet_training_history.csv
```

Model checkpoints, medical-image data, and generated medical-image figures are intentionally excluded from GitHub.

## Reproducibility Notes

- Patient-level splitting prevents data leakage between subsets.
- A fixed random seed of `42` is used.
- Baseline parameters were selected using the validation set.
- The U-Net checkpoint was selected using the validation set.
- The probability threshold was selected using the validation set.
- The test set was evaluated only after all configurations were locked.
- Project files are accessed using paths relative to the project directory.

## Main Conclusion

The classical intensity-based baseline was unable to reliably distinguish tumor tissue from normal bright anatomical structures.

The 2D U-Net learned spatial and multimodal image features and achieved substantially better whole-tumor segmentation:

- Classical baseline test Dice: `0.2425`
- U-Net test Dice: `0.8702`
