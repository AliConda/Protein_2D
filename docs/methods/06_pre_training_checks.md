# Protocol: reproducibility and the pre-training validation protocol

## The protocol (project standing rule, set 2026-12-19)

No model may start a full training run until these stages pass, in order, and the results have
been reported:

1. Input sanity - structures, maps and grids load correctly, values and sparsity as expected.
2. Forward pass - outputs valid and of the expected shape.
3. Loss - finite, and the value an untrained model should give.
4. Gradient flow - gradients reach every weight tensor.
5. Weight update - parameters actually change after an optimiser step.
6. Overfit test - can the model learn 100 proteins. For a 2D/3D comparison, **both** models are
   run on exactly the same 100 proteins.
7. Prediction diversity - predictions differ between proteins; a collapsing spread means the
   model is emitting base rates.
8. Short validation run - validation behaves sensibly over a few epochs.
9. Full training - only then.

The stages are repeated after any change to normalisation, precision, learning rate, optimiser,
architecture, input representation or loss. Passing yesterday does not carry over.

Implementation: `code/preflight.py` (stages 1-8, non-zero exit on failure) and
`overfit_2d_vs_3d.py` (stage 6 across both models, so they always get identical proteins).
Reports: `records/preflight_*.csv`, collected in
`tables/table6_preflight_stages.csv`.

## What the protocol actually caught

- **A learning rate carried across a normalisation change.** When batch normalisation was
  replaced by group normalisation the learning rate was left at 1e-3. Both models then failed the
  overfit test and their prediction spread collapsed to 0.00003. One-variable-at-a-time tests
  showed batch norm at 1e-3 memorises, group norm at 1e-3 does not, and group norm at 1e-4
  memorises essentially perfectly. An 11-hour 3D pilot run had already been spent measuring a
  badly tuned optimiser; its result was voided.
- **A doubly-wrapped loss scaler.** Under mixed precision `compile()` wraps the optimiser in a
  loss-scale optimiser and the accumulation step wrapped it again, giving two independent
  scales. Only visible in the new matched configuration.
- **Loss scaling never applied** in the accumulation step of the 3D model (measured not to be the
  cause of the stall, but wrong, and fixed in the shared code for both models).
- **A trap worth recording**: on a short test under batch normalisation, training loss falls to
  0.0002 while measured Fmax reads 0.068, because Fmax is computed in inference mode and the
  running averages have not caught up. On short tests, judge learning by training loss, not Fmax.
  Group normalisation has no running averages, so train and inference agree.

## What makes a run reproducible here

- Seeds fix weight initialisation, dropout and shuffling; shuffling is re-seeded per epoch so a
  restart does not change the order.
- Every run writes `settings.json` (full configuration), `training_log.csv` (per-epoch loss,
  Fmax, spread, learning rate, minutes, GPU peak, spill flag, step time, read time, stopping
  state) and `status.json`.
- Run folder names encode the configuration (normalisation, precision, micro-batch, learning
  rate, epoch cap, warm-up, subset size, seed), so no configuration can overwrite another.
- Group normalisation and the accumulation step live in one shared file each, imported by both
  models.

## Known residual non-determinism

TensorFlow GPU kernels are not bit-wise deterministic by default
(`TF_DETERMINISTIC_OPS` was not set), so re-running a seed reproduces the configuration and the
data order but not necessarily the last decimal of the loss. 
