# MRI Brain Tumor Segmentation

Final project for the Magnetic Resonance Imaging course.

## Authors

- Shira Atir - Student ID
- Partner Name - Student ID

## Objective

Binary whole-tumor segmentation from multimodal BraTS MRI data.

## Dataset

The project uses the BraTS 2020 training dataset.

Each H5 slice contains:

- An MRI image with shape `(240, 240, 4)`
- A segmentation mask with shape `(240, 240, 3)`

The medical image files are not included in this repository.

## Current progress

- Dataset inspection
- Patient-level train, validation, and test split
- Whole-tumor mask construction
- Dice and IoU implementation
- Volume-level data loading and evaluation

## Project structure

- `src/` - source code and validation scripts
- `results/figures/` - generated figures
- `results/tables/` - dataset summaries and split files
- `notebooks/` - exploratory notebooks