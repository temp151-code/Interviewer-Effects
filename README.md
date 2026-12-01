# Interviewer Effects in Text-Based Depression Detection

This repository contains the experimental code accompanying a study of the model dependence of interviewer information in automatic depression detection using the DAIC-WOZ dataset.

The study compares TF-IDF- and BERT-based supervised classifiers with zero-shot prediction using Qwen3.5-9B across three input views: participant-only, interviewer-only, and full dialogue. Controlled experiments, feature ablation, and paired stratified bootstrap analysis are used to examine the independent and incremental predictive values of interviewer information.

## Repository Contents

| Script | Description |
|---|---|
| `qwen_three_modes.py` | Original zero-shot PHQ-8 score prediction and matched text sampling on the development set. |
| `cscwd_control_v1.py` | Development-set controlled experiments, TF-IDF logistic regression, length control, clinical keyword ablation, and Qwen score prediction. |
| `cscwd_binary_v1.py` | Development-set direct binary classification and score-based AUROC analysis. |
| `cscwd_test_v1.py` | Held-out test prediction, prediction locking, evaluation, and paired stratified bootstrap analysis. |
| `cscwd_evaluate_compat.py` | Compatibility wrapper for test-label CSV column names; label values are unchanged. |
| `cscwd_traditional_extension_v1.py` | Supplementary TF-IDF classifier comparisons. |
| `cscwd_bert_extension_v1.py` | Supplementary classification using frozen BERT document representations. |

## Data and Models

The experiments use the official DAIC-WOZ training, development, and test splits. Evaluation across input views uses the common development cohort (33 participants) and common test cohort (46 participants). The training set contains 107 participants. The training binary labels are derived from the PHQ-8 threshold of 10, correcting the single inconsistency described in the manuscript.

DAIC-WOZ data are not distributed with this repository. Researchers must obtain authorized access from the dataset provider and comply with its data use agreement. Participant-level transcripts, labels, predictions, and extracted representations are not included.

The pretrained models are `Qwen/Qwen3.5-9B` and `bert-base-uncased`. Neither model receives task-specific parameter updates in these experiments. Model weights are not distributed with this repository.

## Software and Execution Environment

The scripts use:

- Python
- NumPy
- scikit-learn
- PyTorch
- Hugging Face Transformers

Qwen and BERT inference was performed using BF16 precision on a CUDA-capable GPU. A compatible Transformers version supporting Qwen3.5 is required. Exact environment and model versions should be preserved when attempting reproduction.

## Experimental Workflow

The following describes the original workflow rather than a standalone installation procedure:

1. Run the original development-set score prediction with `qwen_three_modes.py`.
2. Run `cscwd_control_v1.py` in the `prepare`, `lr`, and `qwen` stages, using `dev_control_v1` as the output directory.
3. Run `cscwd_binary_v1.py` for the development-set score audit and direct binary prediction (`audit` and `run`).
4. Run `cscwd_test_v1.py` in the `prepare`, `lr`, `qwen`, and `lock` stages. Test predictions are locked before evaluation using the test labels. The `evaluate` stage requires the label CSV; the compatibility wrapper can be used for the original CSV schema.
5. Run the supplementary TF-IDF and BERT comparisons using their `dev`, `predict-test`, and `evaluate-test` stages. These scripts also provide a `self-test` stage.

The supplementary classifiers and BERT comparisons were introduced after the primary test results were obtained, without test-based hyperparameter or threshold selection. They should not be interpreted as independent confirmation of the primary findings.

## Reproduction Notes

The source files are provided in their original experimental form to preserve the frozen protocol. Although the files are grouped in the repository root, the scripts retain their original directory dependencies and absolute paths under `/root/autodl-tmp/`.

In the original environment, `qwen_three_modes.py` was located in `daic_cogsci_probes/`, and the remaining six scripts were located in `daic_cscwd_2027/`. The scripts also require the corresponding dataset directories, local model files, and outputs from preceding experimental stages.

Several scripts enforce SHA-256 checks on source files, configurations, labels, or frozen predictions. These checks are intended to preserve experimental provenance and should not be bypassed merely to make a run succeed. A fresh environment may not reproduce the original file hashes exactly. Full end-to-end reproduction in an independent environment has not yet been verified.

The primary experimental settings and results are reported in the accompanying manuscript.
