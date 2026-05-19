//! Compact dense tensor primitives for numerical algorithms.
//!
//! The crate intentionally starts with a small surface area: row-major owned
//! arrays, cheap strided views, checked shape errors, scalar kernels, and
//! matrix primitives that can later delegate to accelerated backends.

#![warn(missing_docs)]

mod array2;
mod array3;
mod arrayn;
mod error;
mod linalg;
mod numeric;
mod preprocessing;
mod rand;
mod view2;
mod view3;
mod workspace;

pub use array2::Array2;
pub use array3::{Array3, Axis3};
pub use arrayn::{ArrayN, ArrayViewMutN, ArrayViewN};
pub use error::{Error, Result};
pub use linalg::{
    CenteredOperator, ColumnScaledOperator, EighResult, LinearOperator, QrResult,
    RandomizedSvdOptions, RowScaledOperator, StandardizedOperator, SvdResult, Transpose,
    approx_reconstruction_error, axpy, batch_randomized_svd, dot, eigh_small,
    explained_variance_ratio, gemm, matmul, norm_l2, pack_block, qr, randomized_range_finder,
    randomized_svd, reorthogonalize, svd_small, thin_qr, unpack_block,
};
pub use numeric::Float;
pub use preprocessing::{
    center_columns_inplace, center_rows_inplace, centered_columns, centered_rows, column_means,
    column_variances, row_means, row_variances, scale_columns_inplace, scale_rows_inplace,
    standardize_columns_inplace, standardize_rows_inplace,
};
pub use view2::{ArrayView2, ArrayViewMut2};
pub use view3::{ArrayView3, ArrayViewMut3};
pub use workspace::{ScratchBuffer, Workspace};
