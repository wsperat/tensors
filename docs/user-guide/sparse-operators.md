# Sparse Operators

`CsrMatrix<T>` provides a minimal compressed sparse row matrix for graph,
Laplacian, and sampling operators that should not be materialized as dense
matrices.

```rust
use tensors::CsrMatrix;

let a = CsrMatrix::from_triplets(
    [3, 4],
    &[
        (0, 0, 2.0),
        (0, 3, -1.0),
        (1, 1, 4.0),
        (2, 2, 3.0),
    ],
)?;

let mut y = [0.0; 3];
a.matvec(&[1.0, 2.0, 3.0, 4.0], &mut y)?;

assert_eq!(y, [-2.0, 8.0, 9.0]);
# Ok::<(), tensors::Error>(())
```

CSR matrices implement `LinearOperator<T>`, so they can be passed to algorithms
that only require `matvec`, `t_matvec`, `matmat`, and `t_matmat`.

The crate deliberately does not implement service-specific graph construction,
kriging objectives, or optimization loops. Those layers can build sparse
operators and feed them into this crate's algebra primitives.
