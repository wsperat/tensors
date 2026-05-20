# tensors

`tensors` is a compact Rust crate for NumPy-like dense array primitives used by
large numerical algorithms. It focuses on predictable row-major storage,
strided views, checked shape errors, and composable matrix operations rather
than trying to clone the full NumPy API.

The first production baseline includes:

- `Array2<T>`, `Array3<T>`, and dynamic `ArrayN<T>` owned arrays.
- Immutable and mutable strided views for 2D, 3D, and dynamic-rank arrays.
- Slicing, transpose views, axis matrix extraction, dynamic axis slicing, and
  contiguous row access.
- Mode unfolding/folding for 3D tensors, for tensor algorithms that alternate
  between tensor and matrix views of the same data.
- NumPy-style non-mutating array operations such as `add`, `mul`, `hadamard`,
  `div`, and `matmul`, with `*_into` variants for reusable output buffers.
- Scalar and explicit SIMD kernels for `dot`, `axpy`, norms, elementwise
  operations, block packing, and blocked `gemm`.
- A `LinearOperator` trait for dense, transposed, centered, scaled, standardized,
  sparse CSR, and future streamed operators.
- Reorthogonalized QR, small eigendecomposition/SVD, randomized SVD, and
  sequential or Rayon-backed batched randomized SVD over 3D tensor slices.
- Fallible constructors for checked dimension arithmetic and allocation errors.

Owned arrays are row-major by default. Traffic/tensor workloads often scan time
or feature rows repeatedly, and row-major storage fits Rust slices and cache
friendly row kernels well. Column-major algorithms remain cheap through
transpose views and explicit packing hooks can be added without changing the
public model.

## Example

```rust
use tensors::{Array2, matmul};

let a = Array2::from_vec([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
let gram = matmul(a.transpose_view(), a.view())?;

assert_eq!(gram.shape(), [3, 3]);
# Ok::<(), tensors::Error>(())
```

## Quality gates

Run the core checks with:

```sh
cargo test
cargo fmt --check
cargo clippy -- -D unsafe-code
cargo test --doc
cargo package --list
```

The crate is implemented without `unsafe` code. CI enforces this with the
same clippy denial shown above.

## Profiling

Run the traffic-oriented profiling harness with:

```sh
cargo run --release --example traffic_profile -- smoke
cargo run --release --example traffic_profile -- city-month
cargo run --release --example traffic_profile -- metro-quarter
cargo run --release --example traffic_profile -- country-year
cargo run --release --example traffic_profile -- qatar-two-month
```

The harness uses synthetic traffic speed tensors shaped like days by sensors by
5-minute intervals. Larger city/country profiles are processed in day windows
instead of materializing a full months- or years-long tensor at once, matching
the way large traffic estimation pipelines are typically operated. Each window
exercises column standardization, workspace-backed GEMM, lazy standardized
operators, randomized SVD, and, for smaller profiles, batched randomized SVD
over daily sensor-time matrices. The `qatar-two-month` profile models 14,500
lane-kilometer series for 60 days at 15-minute resolution.

## License

Licensed under the MIT license.
