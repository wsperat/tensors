# Contributing

This crate is intentionally small, dependency-free, and safe Rust only.

## Development

Run the full local gate before committing:

```sh
cargo fmt --check
cargo test
cargo clippy -- -D unsafe-code
cargo test --doc
cargo package --list
```

For profiling a traffic-tensor workload:

```sh
cargo run --release --example traffic_profile -- smoke
cargo run --release --example traffic_profile -- city-month
```

## Design Constraints

- Do not add BLAS, LAPACK, Python, or other runtime dependencies.
- Keep Rust dependencies at zero unless there is a clear crate-level decision
  to add an optional feature.
- Keep tests centralized under `tests/`.
- Do not use `unsafe`; CI denies unsafe code through clippy.
- Prefer checked APIs that return `Result<T, Error>` for public operations that
  can fail due to shape, stride, rank, dimension, allocation, or numerical
  issues.

## Numerical Work

Start with clear scalar kernels and stable layout behavior. Add performance
specialization only behind the existing safe public APIs, and cover it with
tests against simple reference results.
