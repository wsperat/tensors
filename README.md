# tensors

`tensors` is a compact Rust crate for NumPy-like dense array primitives used by
large numerical algorithms. It focuses on predictable row-major storage,
strided views, checked shape errors, and composable matrix operations rather
than trying to clone the full NumPy API.

The first production baseline includes:

- `Array2<T>`, `Array3<T>`, and dynamic `ArrayN<T>` owned arrays.
- Immutable and mutable strided views for 2D, 3D, and dynamic-rank arrays.
- Slicing, transpose views, axis matrix extraction, and contiguous checks.
- Scalar kernels for `dot`, `axpy`, norms, elementwise operations, and `gemm`.
- A `LinearOperator` trait for dense, transposed, centered, and future sparse or
  streamed operators.
- Thin QR, small SVD support, and a randomized SVD API oriented toward large
  matrix and tensor workflows.

Owned arrays are row-major by default. Traffic/tensor workloads often scan time
or feature rows repeatedly, and row-major storage fits Rust slices and cache
friendly row kernels well. Column-major algorithms remain cheap through
transpose views and explicit packing hooks can be added without changing the
public model.

## Quality gates

Run the core checks with:

```sh
cargo test
cargo clippy -- -D unsafe-code
```
