# Getting Started

Add the crate to a Rust project:

```toml
[dependencies]
tensors-rs = "0.1.2"
```

The package name is `tensors-rs`, while the Rust library name is `tensors`:

```rust
use tensors::{Array2, Array3};
```

## Quality Gates

The repository uses these checks:

```sh
cargo test
cargo fmt --check
cargo clippy -- -D unsafe-code
cargo test --doc
cargo doc --no-deps
cargo package --list
```

## Storage Model

Owned arrays are row-major. This keeps contiguous row access cheap and matches
Rust slice ergonomics. Transposed or strided workflows use views, and matrix
kernels pack blocks before computation when locality matters.
