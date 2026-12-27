# Thor proving ground — simulated-anneal 0.2.0

Measured 2026-12-26 (AKST) on two boxes, `CARGO_BUILD_JOBS=2`, sequential:
ProArt (WSL, x86_64, cargo 1.93.1) and Jetson AGX Thor (aarch64, cargo 1.100.1).
Reproduce: `cargo run --example proving_ground` (deterministic, seeded/fixed inputs).

| check | ProArt | Thor |
|---|---|---|
| tests passed | 41 | 41 |
| test exit | 0 | 0 |
| clippy --all-targets -D warnings exit | 0 | 0 |
| fmt --check exit | 0 | 0 |
| cargo test wall (incl. compile/contention) | 3s | 1s |

Proving-ground example output (parity: **MATCH**):

```
ProArt: PROVING simulated-anneal best=-0.000658920 energy=0.000000434 checksum=-658486
Thor:   PROVING simulated-anneal best=-0.000658920 energy=0.000000434 checksum=-658486
```

License: MIT (manifest + LICENSE file checked). Metadata: homepage,
documentation (docs.rs), readme, keywords, categories completed 2026-12-26.
