# Movie Review Sentiment Classifier

**Technical design** · 17 December 2026  
[Product requirements](PRD.md) · [Implementation](../src/model.py)

The classifier uses **multinomial logistic regression** on word n-gram counts to predict one of five sentiment labels. The default model uses trigrams.

## 1. Execution and data flow

Run from the directory containing `src/` and `data/`.

```powershell
python src/model.py
```

Verified with Python 3.11.9, PyTorch 2.15.0+cu132, pandas 3.1.2, and scikit-learn 1.9.1.

The script prints one test report per learning rate and saves no artifacts. Importing `model.py` also starts training.

```mermaid
flowchart TD
    A["8,528 labeled reviews"] --> B["Stratified split with seed 42"]
    B --> C["6,822 training reviews"]
    B --> D["1,706 validation reviews"]
    C --> E["Build the vocabulary and initialize weights"]
    E --> F["Shuffle paired rows and train one epoch"]
    F --> G["Compute mean validation loss"]
    D --> G
    G --> H{"Early stop or epoch limit?"}
    H -->|No| F
    H -->|Yes| I["Return the best weights and vocabulary"]
    I --> J["Predict labels and print the report"]
    K["3,309 test reviews"] --> J
```

### Data contract

Each headerless TSV row contains a review and an integer label separated by a tab. The script reads text as strings and labels as `torch.int16`. A row-count mismatch raises `MyError`. There are no explicit checks for empty reviews or out-of-range labels.

| Partition | 0 | 1 | 2 | 3 | 4 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 507 | 2,041 | 1,356 | 2,009 | 909 | 6,822 |
| Validation | 127 | 510 | 339 | 502 | 228 | 1,706 |
| Test | 248 | 997 | 656 | 957 | 451 | 3,309 |

`train_test_split` reserves 20% of `new_train.tsv` for validation using `stratify=y_train` and `random_state=42`. Only training rows contribute vocabulary entries and weight updates.

## 2. Function reference

[The driver](../src/model.py#L194-L215) calls `N_gram` once per learning rate. Each batch passes through `str_to_int`, `softmax`, and `Cross_Entropy`. Test inference reuses the encoder and softmax, then predicts with `argmax(dim=0)`.

| Function | Purpose | Output and side effects |
| --- | --- | --- |
| [`N_gram(x_train, x_val, n, loss, alpha)`](../src/model.py#L83-L190) | Builds the training vocabulary, updates weights at learning rate `alpha`, and uses validation loss for early stopping. | Returns `(best_W, word_bag)`. Reads global `y_val` and shuffles `x_train` and global `y_train` in place. |
| [`str_to_int(x, x_int, remaining, batch_size, n, word_bag)`](../src/model.py#L69-L81) | Counts known n-grams in the current batch of reviews. Skips unknown tuples. | Increments the caller's zero-initialized `x_int` matrix in place. Returns `None`. |
| [`softmax(X, W)`](../src/model.py#L27-L33) | Computes `W.T @ X` and normalizes each review's scores across classes. | Returns a $5 \times B$ probability tensor. Each column sums to one. |
| [`Cross_Entropy(p, remaining, Y)`](../src/model.py#L24-L25) | Looks up the probability of each review's true class using the integer labels in `Y`. | Returns the batch mean negative log probability as a scalar tensor. |

`remaining` includes the current batch. The encoder starts at `len(x) - remaining` and the loss function at `len(Y) - remaining`. For the last 42 of 1,706 validation reviews, the first column of `p` corresponds to `y_val[1664]`.

## 3. Tokenization and feature extraction

The tokenizer splits on literal spaces and preserves case and punctuation. Repeated spaces can create empty tokens. `word_bag` maps each distinct training tuple to a column in the count matrix.

For `a good film`, the choice of `n` determines the features.

| Order | Tuples in traversal order |
| --- | --- |
| 1 · Bag of words | `('a',)`, `('good',)`, `('film',)` |
| 2 · Bigrams | `('$', 'a')`, `('a', 'good')`, `('good', 'film')`, `('film', '#')` |
| 3 · Trigrams | `('$', 'a', 'good')`, `('a', 'good', 'film')`, `('good', 'film', '#')` |

For $n>1$, the two boundary tokens yield $\max(0,L+3-n)$ windows for $L$ input tokens. The driver sets `n=3` in two places. Training and test encoding must use the same order.

### Measured validation coverage

Coverage counts the fraction of validation windows found in the training vocabulary, including repeated matches. All three orders use the same split and tokenizer.

| Order | Vocabulary size | Matched windows | Coverage | Reviews with zero matches |
| --- | ---: | ---: | ---: | ---: |
| 1 | 16,151 | 30,214 / 32,331 | 93.45% | 0 |
| 2 | 74,245 | 19,111 / 34,037 | 56.15% | 2 |
| 3 | 111,679 | 6,451 / 32,331 | 19.95% | 131 |

Without a match, only the bias row of `W` contributes to the logits. All 131 such reviews (**7.68%** of validation) receive the same trigram prediction.

## 4. Tensor layout and learning rule

$B$ is the actual batch size and $V$ the vocabulary size. Each column of $X$ represents one review.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `x_train_int` | $B \times V$ | Dense float32 counts before transposition |
| $X$ | $(V+1) \times B$ | One column per review, with a final row of ones |
| $W$ | $(V+1) \times 5$ | Zero-initialized float32 weights, with biases in the last row |
| $Z$, $P$, $Y$ | $5 \times B$ | Logits, probabilities, and one-hot targets, respectively |
| `Y_pred` | $B$ | Class index of each column maximum |

The update uses a one-hot matrix $Y$. The `Y` argument of `Cross_Entropy` holds integer labels.

### Forward pass and loss

$$
Z=W^\top X,\qquad m_j=\max_c Z_{cj},\qquad
P_{cj}=\frac{\exp(Z_{cj}-m_j)}{\sum_{k=0}^{4}\exp(Z_{kj}-m_j)}
$$

Subtracting the column maximum prevents exponential overflow. A true-class probability that underflows to zero still yields infinite loss.

$$
\mathcal{L}=-\frac{1}{B}\sum_{j=1}^{B}\log P_{y_j,j}
$$

### Parameter update

$$
\nabla_W\mathcal{L}=\frac{1}{B}X(P-Y)^\top,\qquad
W\leftarrow W+\frac{\alpha}{B}X(Y-P)^\top
$$

The update uses the analytical gradient directly. Changing the `loss` callback affects checkpoint selection but leaves this gradient unchanged.

## 5. Training and model selection

| Setting | Current value |
| --- | --- |
| Learning rates | `1`, `0.1`, `0.01`, `0.001`, `0.0001` in a Python set |
| Epoch limit | 20 per learning rate |
| Training batches | 106 batches of 64 and one of 38 per epoch |
| Validation batches | 26 batches of 64 and one of 42 per epoch |
| Early stopping | `patience=3` and `min_improve=0.001` |

Each epoch shuffles reviews and labels together with `torch.randperm`. During validation, model weights stay fixed. Each batch contributes its mean loss $\mathcal L_b$ in proportion to its size $B_b$.

$$
\mathcal L_{\mathrm{val}}=\frac{\sum_b B_b\mathcal L_b}{1706}.
$$

Any lower validation loss saves `W.clone()`. A drop of at least 0.001 resets patience. Smaller improvements, ties, and increases each advance the counter. Training stops at three consecutive insufficient improvements or 20 epochs.

### Reproducibility and evaluation

The split is fixed, but the shuffle seed is unset. Each run inherits the previous run's final row order. The driver records neither the best epoch nor its loss and tests every learning rate. The [proposed benchmark protocol](PRD.md#proposed-benchmark-protocol) reserves testing for the configuration selected on validation data.

## 6. Runtime and memory

The CUDA check only prints a message. Training runs on the CPU. With 111,679 trigrams, the model has 558,400 parameters, including five biases.

| Float32 allocation | Shape | Approximate size |
| --- | --- | ---: |
| Weights | 111,680 × 5 | 2.1 MiB |
| Full training batch of counts | 64 × 111,679 | 27.3 MiB |
| Entire test count matrix | 3,309 × 111,679 | 1,409.7 MiB |

These estimates exclude the vocabulary and temporary allocations. Appending the bias row with `torch.cat` allocates another full test matrix. Batching test inference would reduce peak memory.

## 7. Prediction example with an alternative tokenizer

A separate bigram run scored a review of *Once Upon a Time in America*. It treated punctuation as separators, removed `-LRB-` and `-RRB-`, and preserved case and digits. Without sentence splitting, `film. I` produced `('film', 'I')`.

With PyTorch seed 42, the lowest validation loss was 1.3690 at `alpha=1`, epoch 15. The vocabulary contained 72,911 bigrams and matched 67 of 183 windows in this review.

| Label | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Softmax probability | 0.03% | 0.02% | 0.52% | **94.20%** | 5.23% |

The model predicted **3 (positive)**. This single-review result reflects changes to both tokenization and feature order. Reproduction requires retraining with the alternative tokenizer.

## 8. Verification scope

These checks exclude the full learning-rate sweep and end-to-end test scores.

| Check | Observed result |
| --- | --- |
| TSV loading and split | Complete rows and matching partition counts |
| Independent feature counts | Matched `str_to_int` on the last two validation rows for all three orders |
| Zero weights | Uniform probabilities of 0.2 and mean loss $\ln 5 \approx 1.60944$ |
| Partial batches | 65 training rows split into 64 + 1 and 67 validation rows into 64 + 3. Shuffling preserved label alignment. |
| Zero learning rate | Three ties after the first epoch stopped training at epoch 4 |
| One epoch at `alpha=0.1` | Weights changed and probability columns summed to one within floating-point tolerance |

