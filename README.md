# Evaluation of Localization and Faithfulness of XAI Explanations

**Author:** Satrialdi Ergufandi
**Study Program:** Informatics (Undergraduate)
**Faculty:** Faculty of Engineering
**Institution:** Universitas Negeri Padang

## Overview

This repository contains selected source code, configurations, research notebooks, and visual artifacts for evaluating XAI localization and faithfulness in diabetic retinopathy classification.

The classification model is ResNet-50, trained on APTOS 2019. XAI evaluation uses the IDRiD dataset.

## Explainability Methods

- Grad-CAM
- Grad-CAM++
- LayerCAM

## Lesion Localization

- Microaneurysms (MA)
- Haemorrhages (HE)
- Hard Exudates (EX)

Soft Exudates (SE) are excluded because of incomplete annotation availability. Lesion annotations are used to evaluate explanation localization, not for supervised classifier training.

## Repository Contents

- `configs/`: baseline training configuration.
- `src/models/`: ResNet-50 training implementation.
- `notebooks/06_xai_20_samples.ipynb`: XAI evaluation notebook.
- `notebooks/07_xai_overlay_visualization.ipynb`: overlay visualization.
- Six IDRiD visual comparison and audit images.
- `requirements.txt`: Python dependencies.

## Environment

- Python 3.11
- PyTorch 2.14.1
- Torchvision 0.29.1
- CUDA-enabled GPU for the current training implementation.

Install dependencies using `pip install -r requirements.txt`. Install PyTorch and Torchvision separately using builds compatible with your operating system and CUDA version.

## Data and Checkpoints

Datasets, trained checkpoints, and large intermediate outputs are not included. Obtain datasets from their official sources and follow their licenses and terms. Configure the required data and checkpoint paths before running scripts or notebooks.

## Training and Evaluation

The baseline configuration is `configs/baseline_resnet50_training.yaml`. The current training script calculates its final reported metrics using the validation loader. These metrics must not be interpreted as internal test-set results.

Notebook outputs have been cleared in the publication copies. Required datasets, manifests, heatmaps, and checkpoints must be available before execution.

For Notebook 07, set the `DR_XAI_SAMPLE_ID` environment variable to the sample identifier to visualize.

## Reproducibility

- Use the provided baseline configuration.
- Keep dataset split manifests consistent with the research protocol.
- Use compatible PyTorch, Torchvision, and CUDA versions.
- Do not interpret validation metrics as independent test results.

This repository contains selected research implementation files and visual artifacts, not the complete research data or all intermediate experiment outputs.
