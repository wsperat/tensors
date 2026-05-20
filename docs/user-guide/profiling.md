# Profiling Traffic Workloads

The repository includes a traffic-oriented profiling example:

```sh
cargo run --release --example traffic_profile -- smoke
cargo run --release --example traffic_profile -- city-month
cargo run --release --example traffic_profile -- metro-quarter
cargo run --release --example traffic_profile -- country-year
cargo run --release --example traffic_profile -- qatar-two-month
```

The `qatar-two-month` profile models:

- 14,500 lane-kilometer series
- 60 days
- 96 intervals per day
- 15-minute resolution

The larger profiles process data in windows instead of materializing every
intermediate for the full period. That matches the intended country/city-scale
traffic workflow where algorithms run over months or years.

## Full Allocation Test

The ignored integration test allocates the full Qatar-scale tensor:

```sh
cargo test --test qatar_scale -- --ignored --nocapture
```

This test is intentionally ignored in normal CI because it allocates hundreds of
MiB.
