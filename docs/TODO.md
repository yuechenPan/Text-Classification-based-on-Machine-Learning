# Movie Review Sentiment Classifier

**TODO** · 17 December 2026  
[Product requirements](PRD.md#functional-requirements) · [Technical design](DesignDoc.md) · [Implementation](../src/model.py)

The next milestone is a reproducible benchmark with one final test report. The current script selects the best epoch for each learning rate, then evaluates every candidate on the test set.

## 1. Select a model using validation data only · R5

- [ ] **Isolate candidate runs.** Start each run from the same text and label order, reset the PyTorch shuffle seed, and iterate over an ordered list of learning rates. Reversing the candidate order should leave each candidate's validation results unchanged.
- [ ] **Return the best checkpoint and its metrics.** Extend `N_gram` to return the best epoch and mean validation cross-entropy alongside `best_W` and `word_bag`. Keep the feature order and tokenizer settings with the checkpoint.
- [ ] **Select across runs.** Rank candidates by mean cross-entropy on all 1,706 validation reviews. The selection step must run without access to `new_test.tsv`.
- [ ] **Evaluate the selected model once.** Move test evaluation outside the candidate loop. Verify that the final report covers all 3,309 reviews and includes accuracy, per-class precision, recall, F1, support, and macro and weighted averages.

## 2. Compare configurations and publish results · R6

- [ ] **Compare feature orders.** Use one shared `n` setting for training and inference. Run unigrams, bigrams, and trigrams at each of the five existing learning rates with identical preprocessing. Record all 15 validation results.
- [ ] **Isolate the effect of tokenization.** At a fixed feature order and learning rate, compare the default space-based tokenizer with punctuation removal. Specify how sentence boundaries are handled. Report feature coverage and the number of reviews with zero matches.
- [ ] **Compare training objectives.** Implement an alternative loss and its corresponding gradient. Verify the gradient on a small batch and keep validation cross-entropy as the common selection metric.
- [ ] **Export the benchmark.** Save per-epoch training and validation curves, plus a table with each configuration, seed, best epoch, validation cross-entropy, accuracy, macro F1, and coverage. Publish the selected configuration and its final test report separately.

## 3. Engineering improvements

These follow-ups can proceed independently of the benchmark.

- [ ] **Batch test inference.** Replace the [full test feature matrix](DesignDoc.md#6-runtime-and-memory) with batches of 64. Include the final 45 reviews and verify that predictions match full-batch inference on a small fixture.
- [ ] **Validate input rows.** Reject missing review text, malformed TSV rows, and labels outside the integer range 0–4. Include the file name and row number in each error.
- [ ] **Share tokenization and feature extraction.** Use the same functions for vocabulary construction and encoding. Cover repeated spaces, punctuation, boundary markers, repeated features, and unseen tuples in automated tests.
- [ ] **Stabilize cross-entropy.** Compute the loss from logits with log-sum-exp. Verify a finite loss when the true class logit trails the maximum by 1,000 and a mean loss of approximately 1.60944 for zero logits.
- [ ] **Make the module safe to import.** Move data loading and the training driver behind a main entry point. Importing the module should neither read TSV files nor start training.
- [ ] **Automate regression checks.** Turn the [verification cases](DesignDoc.md#8-verification-scope) into repeatable tests for text-label alignment, partial batches, probability normalization, early stopping, and checkpoint restoration.

## 4. Optional extensions

- [ ] **Support inference without retraining.** Save and reload the weights, vocabulary, label mapping, and preprocessing settings. Verify that the same review produces matching probabilities before and after reloading.
- [ ] **Evaluate CUDA acceleration.** Add explicit device selection with a CPU fallback. Compare CPU and GPU predictions, peak memory, and elapsed time on the same workload, including feature extraction and data transfers.
