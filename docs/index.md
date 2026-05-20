# tensors

`tensors` is a compact Rust crate for dense tensor and matrix primitives used by
large numerical algorithms. It is intentionally smaller than NumPy: the crate
focuses on predictable storage, checked views, reusable workspaces, and
composable linear algebra.

The current baseline includes:

- `Array2<T>`, `Array3<T>`, and dynamic `ArrayN<T>` owned arrays.
- Immutable and mutable strided views.
- 3D tensor slicing, mode unfolding, and folding.
- NumPy-style non-mutating elementwise operations, reductions, SIMD Level-1
  kernels, and blocked GEMM.
- Memory-efficient `*_into` APIs for callers that want reusable output buffers.
- Dense and sparse `LinearOperator` implementations.
- QR, small eigendecomposition/SVD, randomized SVD, and batch randomized SVD.

## Design Constraints

- Pure Rust crate.
- MIT licensed.
- No BLAS/LAPACK dependency.
- No `unsafe` code in crate sources; CI enforces `cargo clippy -- -D unsafe-code`.
- Tests live in `tests/`, not inside source files.

## Quick Example

```rust
use tensors::{Array2, matmul};

let a = Array2::from_vec([2, 3], vec![
    1.0, 2.0, 3.0,
    4.0, 5.0, 6.0,
])?;
let gram = matmul(a.transpose_view(), a.view())?;

assert_eq!(gram.shape(), [3, 3]);
# Ok::<(), tensors::Error>(())
```

## API Reference

The full Rust API documentation is built with `cargo doc` and published next to
this site.

[Open Rust API reference](api/index.md)
