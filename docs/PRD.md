# Movie Review Sentiment Classifier

**Product requirements** · 17 December 2026  
[Technical design](DesignDoc.md) · [Python implementation](../src/model.py)

## Overview

The classifier assigns each English movie review one of five sentiment labels, from very negative to very positive. It uses counts of consecutive words to train a linear model on a CPU.

The command-line workflow reads two labeled TSV files and trains a separate trigram model for each of five learning rates. Each run prints a classification report that shows how performance varies across sentiment classes.

## Use cases

| Use case | Decision | Evidence |
| --- | --- | --- |
| Evaluate a sentiment model | Identify classes with low precision or recall | Per-class precision, recall, F1, and support |
| Diagnose vocabulary coverage | Identify how often predictions rely entirely on class biases | Fraction of reviews with no matching features |
| Compare model configurations | Select a feature order and learning rate for a given dataset | Validation metrics on a fixed split with consistent preprocessing |

## Prediction contract

Each input row represents one complete review. The model predicts a single label even when individual sentences express different opinions. The numbers 0 through 4 identify sentiment categories. They carry no assumption of equal distance between categories.

| Label | Meaning |
| ---: | --- |
| 0 | Very negative |
| 1 | Negative |
| 2 | Neutral |
| 3 | Positive |
| 4 | Very positive |

The model computes five probabilities in label order and predicts the class with the highest probability. The command reports aggregate metrics. Per-review probabilities, weights, and the vocabulary remain in memory only for the duration of the run.

## Data and operating constraints

The dataset contains complete reviews relabeled by a language model. Reported scores measure agreement with those labels. Each headerless TSV row contains review text followed by a tab and an integer label.

| Partition | Rows | Source | Role in the current workflow |
| --- | ---: | --- | --- |
| Training | 6,822 | [Training TSV](../data/new_train.tsv), stratified 80% split | Build the vocabulary and update model weights |
| Validation | 1,706 | Remaining 20% of the same file | Select the best epoch within each run |
| Test | 3,309 | [Test TSV](../data/new_test.tsv) | Evaluate the weights selected for each learning rate |

The script expects the file paths and row counts above. It uses pandas for input, PyTorch tensor operations for training, and scikit-learn for splitting and reporting. The current release supports local batch evaluation. It has no saved-model inference interface or hosted API.

## Functional requirements

R1–R4 describe the current implementation. R5 and R6 define proposed improvements to model selection and reporting.

| ID | Requirement and acceptance check | Current status |
| --- | --- | --- |
| R1 | Load 8,528 development rows and 3,309 test rows. Split development data by label with a fixed split seed. | Implemented. The script checks row counts. |
| R2 | Build the vocabulary from training reviews only. Reuse it without adding unseen validation or test features. | Implemented. The entry point uses trigrams. |
| R3 | Train in shuffled mini-batches, include every partial batch, and retain the weights with the lowest mean loss across the validation set for each run. | Implemented in memory. |
| R4 | Produce one prediction per test row and report accuracy, class metrics, macro averages, and weighted averages. Total support must equal 3,309. | Implemented for each learning rate. |
| R5 | Select the configuration using validation results alone and evaluate the selected model once on the test set. | Open. The script currently evaluates all five learning rates on the test set. |
| R6 | Compare feature orders, learning rates, and loss functions in separate experiments. Record settings, validation curves, and a comparison table. | Partial. The script varies the learning rate and uses cross-entropy throughout. |

## Evaluation criteria

**Model selection.** Each run retains the weights from the epoch with the lowest mean validation cross-entropy. The proposed comparison uses this same metric to rank configurations across runs.

**Classification quality.** Accuracy measures the fraction of correct predictions. Macro F1 gives each class equal weight despite differences in frequency. The validation split contains 127 very negative reviews and 510 negative reviews.

**Baseline.** Always predicting the most frequent training label, 1, gives **29.89% validation accuracy** (510 of 1,706 reviews). The project sets no minimum accuracy or F1 threshold.

**Feature coverage.** The default trigram vocabulary matches no features in 131 of 1,706 validation reviews. For those reviews, only the learned class biases influence the prediction. The [technical design](DesignDoc.md) breaks down coverage by feature order.

### Proposed benchmark protocol

1. Fix the split, shuffle seed, and preprocessing. Compare unigrams, bigrams, and trigrams using the same learning-rate candidates.
2. Record the best epoch, validation cross-entropy, macro F1, accuracy, and number of reviews with no matching features for each configuration.
3. Choose the configuration before inspecting test metrics. Report the selected configuration, the validation evidence, and its final test report together.
4. Document any separate preprocessing experiment, including punctuation handling. Use individual predictions to illustrate behavior and the full test set to estimate accuracy.
