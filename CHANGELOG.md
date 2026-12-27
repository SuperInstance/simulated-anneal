# Changelog

## 0.2.1

Hardening release: version 0.2.0->0.2.1; README install snippet version synced; README related-crates cross-links; CI: fmt + clippy --all-targets + timeout/concurrency caps.

## 0.2.0

- `run` returns the best state together with its energy, not the final state.
  It needs `S: Clone`.
- `AdaptiveSchedule` cools: `run` now reports the acceptance rate to the
  schedule. `update` moved to the `TemperatureSchedule` trait.
- Each annealer takes its own random stream, so multi-start runs differ.
- The generator is SplitMix64; `gen_bool` no longer alternates. Seeded results
  differ from 0.1.
- Constructors and runs return `Result` instead of panicking. NaN energy is an error.
- A one-step linear schedule has temperature `t_start`, not NaN.
