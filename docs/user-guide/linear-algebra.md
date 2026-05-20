# Linear Algebra

The crate exposes checked dense matrix primitives:

- `dot`, `dot_f32`, `dot_f64`
- `axpy`, `axpy_f32`, `axpy_f64`
- `norm_l2`, `norm_l2_f32`, `norm_l2_f64`
- `gemm`
- `gemm_with_workspace`
- `matmul`
- `Array2::matmul`
- `Array2::matmul_into`
- `qr`, `thin_qr`, `reorthogonalize`
- `eigh_small`, `svd_small`
- `randomized_svd`
- `batch_randomized_svd`
- `batch_randomized_svd_parallel`

## GEMM

`gemm` implements:

```text
C = alpha * op(A) * op(B) + beta * C
```

Transpose flags select `op(A)` and `op(B)` without materializing transposed
copies.

For NumPy-style use, prefer `matmul` or `Array2::matmul`; both allocate a new
result and leave inputs unchanged:

```rust
use tensors::Array2;

let a = Array2::from_vec([2, 2], vec![1.0, 2.0, 3.0, 4.0])?;
let b = Array2::from_vec([2, 1], vec![10.0, 20.0])?;
let c = a.matmul(b.view())?;

assert_eq!(c.as_slice(), &[50.0, 110.0]);
assert_eq!(a.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
# Ok::<(), tensors::Error>(())
```

For large repeated products, reuse the output buffer:

```rust
use tensors::Array2;

let a = Array2::from_vec([2, 2], vec![1.0, 2.0, 3.0, 4.0])?;
let b = Array2::from_vec([2, 1], vec![10.0, 20.0])?;
let mut out = Array2::zeros([2, 1]);

a.matmul_into(b.view(), out.view_mut())?;

assert_eq!(out.as_slice(), &[50.0, 110.0]);
# Ok::<(), tensors::Error>(())
```

## Linear Operators

Algorithms can consume any type implementing `LinearOperator<T>`. Dense arrays,
views, preprocessing wrappers, transposes, and CSR sparse matrices all use the
same interface:

```rust
use tensors::{Array2, LinearOperator};

let a = Array2::from_vec([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
let mut y = [0.0; 2];

a.matvec(&[1.0, 0.0, -1.0], &mut y)?;
assert_eq!(y, [-2.0, -2.0]);
# Ok::<(), tensors::Error>(())
```
