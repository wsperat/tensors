//! Compact dense tensor primitives for numerical algorithms.
//!
//! The crate intentionally starts with a small surface area: row-major owned
//! arrays, cheap strided views, checked shape errors, scalar kernels, and
//! matrix primitives that can later delegate to accelerated backends.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

mod array2;
mod array3;
mod arrayn;
mod error;
mod linalg;
mod numeric;
mod rand;
mod view2;
mod view3;

pub use array2::Array2;
pub use array3::{Array3, Axis3};
pub use arrayn::{ArrayN, ArrayViewMutN, ArrayViewN};
pub use error::{Error, Result};
pub use linalg::{
    CenteredOperator, LinearOperator, RandomizedSvdOptions, SvdResult, Transpose, axpy, dot,
    explained_variance_ratio, gemm, matmul, norm_l2, randomized_range_finder, randomized_svd,
    thin_qr,
};
pub use numeric::Float;
pub use view2::{ArrayView2, ArrayViewMut2};
pub use view3::{ArrayView3, ArrayViewMut3};
