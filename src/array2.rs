//! Owned two-dimensional row-major arrays.

use core::ops::{Index, IndexMut};

use crate::error::{Error, Result};
use crate::numeric::Float;
use crate::view2::{ArrayView2, ArrayViewMut2};

/// Owned 2D row-major array.
#[derive(Clone, Debug, PartialEq)]
pub struct Array2<T> {
    data: Vec<T>,
    rows: usize,
    cols: usize,
}

impl<T> Array2<T> {
    /// Build an array from row-major data.
    pub fn from_vec(shape: [usize; 2], data: Vec<T>) -> Result<Self> {
        let expected = shape[0]
            .checked_mul(shape[1])
            .ok_or(Error::DimensionTooLarge)?;
        if data.len() != expected {
            return Err(Error::shape(vec![expected], vec![data.len()]));
        }
        Ok(Self {
            data,
            rows: shape[0],
            cols: shape[1],
        })
    }

    /// Build an array from a function over `(row, col)`.
    pub fn from_fn(shape: [usize; 2], mut f: impl FnMut(usize, usize) -> T) -> Self {
        let len = shape[0] * shape[1];
        let mut data = Vec::with_capacity(len);
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                data.push(f(i, j));
            }
        }
        Self {
            data,
            rows: shape[0],
            cols: shape[1],
        }
    }

    /// Shape as `[rows, cols]`.
    #[inline]
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Row-major strides in elements.
    #[inline]
    pub fn strides(&self) -> [isize; 2] {
        [self.cols as isize, 1]
    }

    /// Number of elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the array has zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Owned arrays are compact row-major contiguous.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        true
    }

    /// Borrow the row-major backing slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Borrow the row-major backing slice mutably.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consume into the backing vector.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Immutable strided view.
    pub fn view(&self) -> ArrayView2<'_, T> {
        ArrayView2::from_raw_parts(&self.data, self.shape(), self.strides(), 0)
    }

    /// Mutable strided view.
    pub fn view_mut(&mut self) -> ArrayViewMut2<'_, T> {
        ArrayViewMut2::from_raw_parts(
            &mut self.data,
            [self.rows, self.cols],
            [self.cols as isize, 1],
            0,
        )
    }

    /// Transpose view without copying.
    pub fn transpose_view(&self) -> ArrayView2<'_, T> {
        self.view().transpose()
    }

    /// Get an element reference.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<&T> {
        (row < self.rows && col < self.cols).then(|| &self.data[row * self.cols + col])
    }

    /// Get a mutable element reference.
    #[inline]
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut T> {
        (row < self.rows && col < self.cols).then(|| &mut self.data[row * self.cols + col])
    }

    /// Row as a one-row matrix view.
    pub fn row(&self, row: usize) -> Result<ArrayView2<'_, T>> {
        self.view().row(row)
    }

    /// Column as an `rows x 1` matrix view.
    pub fn col(&self, col: usize) -> Result<ArrayView2<'_, T>> {
        self.view().col(col)
    }

    /// Half-open row slice.
    pub fn rows_range(&self, start: usize, end: usize) -> Result<ArrayView2<'_, T>> {
        self.view().rows_range(start, end)
    }

    /// Half-open column slice.
    pub fn cols_range(&self, start: usize, end: usize) -> Result<ArrayView2<'_, T>> {
        self.view().cols_range(start, end)
    }

    /// Reshape without changing storage order.
    pub fn reshape(mut self, shape: [usize; 2]) -> Result<Self> {
        let expected = shape[0]
            .checked_mul(shape[1])
            .ok_or(Error::DimensionTooLarge)?;
        if expected != self.data.len() {
            return Err(Error::shape(vec![self.data.len()], vec![expected]));
        }
        self.rows = shape[0];
        self.cols = shape[1];
        Ok(self)
    }
}

impl<T: Clone> Array2<T> {
    /// Fill a new array with `value`.
    pub fn filled(shape: [usize; 2], value: T) -> Self {
        Self {
            data: vec![value; shape[0] * shape[1]],
            rows: shape[0],
            cols: shape[1],
        }
    }

    /// Clone into compact row-major storage.
    pub fn clone_contiguous(view: ArrayView2<'_, T>) -> Self {
        Self::from_fn(view.shape(), |i, j| view[(i, j)].clone())
    }
}

impl<T: Float> Array2<T> {
    /// Array filled with zeros.
    pub fn zeros(shape: [usize; 2]) -> Self {
        Self::filled(shape, T::zero())
    }

    /// Array filled with ones.
    pub fn ones(shape: [usize; 2]) -> Self {
        Self::filled(shape, T::one())
    }

    /// Allocate another array with the same shape, filled with zeros.
    pub fn zeros_like(&self) -> Self {
        Self::zeros(self.shape())
    }

    /// Scale in place.
    pub fn scale(&mut self, alpha: T) {
        for value in &mut self.data {
            *value *= alpha;
        }
    }

    /// In-place addition.
    pub fn add_assign_view(&mut self, other: ArrayView2<'_, T>) -> Result<()> {
        if self.shape() != other.shape() {
            return Err(Error::shape(self.shape(), other.shape()));
        }
        for i in 0..self.rows {
            for j in 0..self.cols {
                self[(i, j)] += other[(i, j)];
            }
        }
        Ok(())
    }

    /// Hadamard product in place.
    pub fn mul_assign_view(&mut self, other: ArrayView2<'_, T>) -> Result<()> {
        if self.shape() != other.shape() {
            return Err(Error::shape(self.shape(), other.shape()));
        }
        for i in 0..self.rows {
            for j in 0..self.cols {
                self[(i, j)] *= other[(i, j)];
            }
        }
        Ok(())
    }

    /// Map values in place.
    pub fn map_inplace(&mut self, mut f: impl FnMut(T) -> T) {
        for value in &mut self.data {
            *value = f(*value);
        }
    }

    /// Sum all elements.
    pub fn sum(&self) -> T {
        self.data.iter().copied().sum()
    }

    /// Mean of all elements, or zero for an empty array.
    pub fn mean(&self) -> T {
        if self.is_empty() {
            T::zero()
        } else {
            self.sum() / T::from_f64(self.len() as f64)
        }
    }
}

impl<T> Index<(usize, usize)> for Array2<T> {
    type Output = T;

    fn index(&self, index: (usize, usize)) -> &Self::Output {
        self.get(index.0, index.1)
            .expect("array index out of bounds")
    }
}

impl<T> IndexMut<(usize, usize)> for Array2<T> {
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        self.get_mut(index.0, index.1)
            .expect("array index out of bounds")
    }
}
