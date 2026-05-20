# Changelog

All notable changes to this crate are documented here.

## 0.1.2 - Unreleased

- Added NumPy-style non-mutating array operations for `Array2` and `Array3`.
- Added `*_into` APIs for reusable output buffers.
- Added `Array2::matmul` and `Array2::matmul_into`.

## 0.1.1

- Added MkDocs documentation and GitHub Pages publishing.
- Added tensor unfolding/folding and CSR sparse operators.

## 0.1.0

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
