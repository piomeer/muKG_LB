# C1-Q1 Official-Split Quality Protocol

This protocol compares the declared BL and GPU runtime paths without claiming
sampler semantic equivalence.

## Frozen configuration

- Dataset: FB15k-237 official train/valid/test splits (272115/17535/20466).
- Model: SimpleTransE, dimension 400, margin 1.0, Adam, learning rate 0.001.
- Scheduler: RandomSorter(seed=42) + ChunkPacker.
- Batch size: 5000; negatives per positive: 150.
- BL: original CPU Bernoulli head/tail corruption with train-triple collision filtering.
- GPU: tail-only `GPUNegativeSampler` with batch positive-tail filtering.
- Paired seeds: 42–47, independent processes, counterbalanced BL/GPU order.

## Training and evaluation

Validation is run at epochs 10, 15, ..., 100. A checkpoint is selected by
maximum filtered validation MRR, with ties resolved by the earliest epoch.
After at least epoch 30, four consecutive validation observations with less
than 1e-4 MRR improvement trigger early stopping. The maximum is 100 epochs.
The official test split is evaluated once after checkpoint selection and is
never used to select an epoch.

Filtered ranking masks every known train/valid/test triple except the target;
head and tail queries are averaged. Reported metrics are filtered/raw MRR and
Hits@1/5/10. Query-level final-test ranks are retained for recomputation.

## Statistical decision

The primary endpoint is the paired GPU/BL filtered-test MRR ratio. A one-sided
95% log-ratio t lower bound of at least 0.95 establishes non-inferiority. The
three Hits endpoints are secondary and use Holm correction. Loss is a finite
training/convergence diagnostic only because the sampler distributions differ.
