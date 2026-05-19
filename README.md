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
- Scalar kernels for `dot`, `axpy`, norms, elementwise operations, block packing,
  and blocked `gemm`.
- A `LinearOperator` trait for dense, transposed, centered, scaled, standardized,
  and future sparse or streamed operators.
- Reorthogonalized QR, small eigendecomposition/SVD, randomized SVD, and batched
  randomized SVD over 3D tensor slices.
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

## License

Licensed under either of:

- Apache License, Version 2.0
- MIT license
