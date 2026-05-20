# Changelog

All notable changes to this crate are documented here.

## 0.1.0 - Unreleased

Initial public crate baseline:

- Row-major `Array2`, `Array3`, and dynamic-rank `ArrayN`.
- Immutable and mutable strided views for fixed and dynamic ranks.
- Slicing, transpose views, axis matrix extraction, dynamic axis slicing, and
  contiguous row-slice access.
- Elementwise operations, reductions, random fills, `dot`, `axpy`, norms,
  packing helpers, and workspace-backed blocked `gemm`.
- `LinearOperator` abstractions for dense, transposed, centered, scaled, and
  standardized operators.
- Reorthogonalized QR, small symmetric eigendecomposition, small dense SVD,
  randomized SVD, reconstruction-error checks, and batch randomized SVD over
  3D tensor slices.
- Fallible constructors for checked dimension arithmetic and allocation
  failures.
- Minimal Rust dependencies and no `unsafe` code.
