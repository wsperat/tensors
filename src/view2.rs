//! Two-dimensional strided array views.

use core::marker::PhantomData;
use core::ops::{Index, IndexMut};

use crate::error::{Error, Result};

/// Immutable 2D array view.
#[derive(Clone, Copy, Debug)]
pub struct ArrayView2<'a, T> {
    pub(crate) data: &'a [T],
    pub(crate) shape: [usize; 2],
    pub(crate) strides: [isize; 2],
    pub(crate) offset: isize,
}

/// Mutable 2D array view.
#[derive(Debug)]
pub struct ArrayViewMut2<'a, T> {
    pub(crate) ptr: *mut T,
    pub(crate) len: usize,
    pub(crate) shape: [usize; 2],
    pub(crate) strides: [isize; 2],
    pub(crate) offset: isize,
    pub(crate) marker: PhantomData<&'a mut [T]>,
}

impl<'a, T> ArrayView2<'a, T> {
    /// Create a checked immutable view.
    pub fn new(
        data: &'a [T],
        shape: [usize; 2],
        strides: [isize; 2],
        offset: isize,
    ) -> Result<Self> {
        validate_view(data.len(), &shape, &strides, offset)?;
        Ok(Self {
            data,
            shape,
            strides,
            offset,
        })
    }

    pub(crate) fn from_raw_parts(
        data: &'a [T],
        shape: [usize; 2],
        strides: [isize; 2],
        offset: isize,
    ) -> Self {
        Self {
            data,
            shape,
            strides,
            offset,
        }
    }

    /// Shape as `[rows, cols]`.
    #[inline]
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.shape[0]
    }

    /// Number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.shape[1]
    }

    /// Strides in elements.
    #[inline]
    pub fn strides(&self) -> [isize; 2] {
        self.strides
    }

    /// Number of elements in the logical view.
    #[inline]
    pub fn len(&self) -> usize {
        self.shape[0] * self.shape[1]
    }

    /// Whether the logical view has no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the view is compact row-major contiguous.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        is_compact_row_major(self.shape, self.strides)
    }

    /// Borrow the backing slice if this view covers it contiguously.
    pub fn as_slice(&self) -> Option<&'a [T]> {
        if !self.is_contiguous() {
            return None;
        }
        let start = self.offset as usize;
        let end = start + self.len();
        Some(&self.data[start..end])
    }

    /// Get a copied reference at `(row, col)`.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<&'a T> {
        if row >= self.rows() || col >= self.cols() {
            return None;
        }
        Some(&self.data[self.linear_index(row, col)])
    }

    /// Return a transpose view without copying.
    #[inline]
    pub fn transpose(self) -> Self {
        Self {
            data: self.data,
            shape: [self.shape[1], self.shape[0]],
            strides: [self.strides[1], self.strides[0]],
            offset: self.offset,
        }
    }

    /// Return a row view as a one-row matrix.
    pub fn row(&self, row: usize) -> Result<Self> {
        if row >= self.rows() {
            return Err(Error::IndexOutOfBounds);
        }
        Ok(Self {
            data: self.data,
            shape: [1, self.cols()],
            strides: self.strides,
            offset: self.offset + row as isize * self.strides[0],
        })
    }

    /// Return a column view as an `rows x 1` matrix.
    pub fn col(&self, col: usize) -> Result<Self> {
        if col >= self.cols() {
            return Err(Error::IndexOutOfBounds);
        }
        Ok(Self {
            data: self.data,
            shape: [self.rows(), 1],
            strides: self.strides,
            offset: self.offset + col as isize * self.strides[1],
        })
    }

    /// Slice a half-open row range.
    pub fn rows_range(&self, start: usize, end: usize) -> Result<Self> {
        if start > end || end > self.rows() {
            return Err(Error::IndexOutOfBounds);
        }
        Ok(Self {
            data: self.data,
            shape: [end - start, self.cols()],
            strides: self.strides,
            offset: self.offset + start as isize * self.strides[0],
        })
    }

    /// Slice a half-open column range.
    pub fn cols_range(&self, start: usize, end: usize) -> Result<Self> {
        if start > end || end > self.cols() {
            return Err(Error::IndexOutOfBounds);
        }
        Ok(Self {
            data: self.data,
            shape: [self.rows(), end - start],
            strides: self.strides,
            offset: self.offset + start as isize * self.strides[1],
        })
    }

    #[inline]
    pub(crate) fn linear_index(&self, row: usize, col: usize) -> usize {
        (self.offset + row as isize * self.strides[0] + col as isize * self.strides[1]) as usize
    }
}

impl<'a, T> ArrayViewMut2<'a, T> {
    /// Create a checked mutable view.
    pub fn new(
        data: &'a mut [T],
        shape: [usize; 2],
        strides: [isize; 2],
        offset: isize,
    ) -> Result<Self> {
        validate_view(data.len(), &shape, &strides, offset)?;
        Ok(Self {
            ptr: data.as_mut_ptr(),
            len: data.len(),
            shape,
            strides,
            offset,
            marker: PhantomData,
        })
    }

    pub(crate) fn from_raw_parts(
        data: &'a mut [T],
        shape: [usize; 2],
        strides: [isize; 2],
        offset: isize,
    ) -> Self {
        Self {
            ptr: data.as_mut_ptr(),
            len: data.len(),
            shape,
            strides,
            offset,
            marker: PhantomData,
        }
    }

    /// Shape as `[rows, cols]`.
    #[inline]
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.shape[0]
    }

    /// Number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.shape[1]
    }

    /// Strides in elements.
    #[inline]
    pub fn strides(&self) -> [isize; 2] {
        self.strides
    }

    /// Number of elements in the logical view.
    #[inline]
    pub fn len(&self) -> usize {
        self.shape[0] * self.shape[1]
    }

    /// Whether the logical view has no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the view is compact row-major contiguous.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        is_compact_row_major(self.shape, self.strides)
    }

    /// Immutable view over the same region.
    pub fn as_view(&self) -> ArrayView2<'_, T> {
        ArrayView2 {
            // SAFETY: `ptr` and `len` originate from a valid mutable slice and
            // the returned shared borrow is tied to `&self`.
            data: unsafe { core::slice::from_raw_parts(self.ptr.cast_const(), self.len) },
            shape: self.shape,
            strides: self.strides,
            offset: self.offset,
        }
    }

    /// Borrow the backing slice if this view covers it contiguously.
    pub fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        if !self.is_contiguous() {
            return None;
        }
        let start = self.offset as usize;
        // SAFETY: `ptr` and `len` originate from a valid mutable slice,
        // validated metadata keeps the compact span in range, and `&mut self`
        // guarantees uniqueness for the returned borrow.
        Some(unsafe { core::slice::from_raw_parts_mut(self.ptr.add(start), self.len()) })
    }

    /// Get an immutable element reference.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<&T> {
        if row >= self.rows() || col >= self.cols() {
            return None;
        }
        // SAFETY: checked bounds plus validated strides keep the index in range.
        Some(unsafe { &*self.ptr.add(self.linear_index(row, col)) })
    }

    /// Get a mutable element reference.
    #[inline]
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut T> {
        if row >= self.rows() || col >= self.cols() {
            return None;
        }
        // SAFETY: checked bounds plus `&mut self` uniqueness.
        Some(unsafe { &mut *self.ptr.add(self.linear_index(row, col)) })
    }

    /// Return a transpose view without copying.
    pub fn transpose(self) -> Self {
        Self {
            ptr: self.ptr,
            len: self.len,
            shape: [self.shape[1], self.shape[0]],
            strides: [self.strides[1], self.strides[0]],
            offset: self.offset,
            marker: PhantomData,
        }
    }

    /// Return a mutable row view as a one-row matrix.
    pub fn row_mut(&mut self, row: usize) -> Result<ArrayViewMut2<'_, T>> {
        if row >= self.rows() {
            return Err(Error::IndexOutOfBounds);
        }
        Ok(ArrayViewMut2 {
            ptr: self.ptr,
            len: self.len,
            shape: [1, self.cols()],
            strides: self.strides,
            offset: self.offset + row as isize * self.strides[0],
            marker: PhantomData,
        })
    }

    /// Return a mutable column view as an `rows x 1` matrix.
    pub fn col_mut(&mut self, col: usize) -> Result<ArrayViewMut2<'_, T>> {
        if col >= self.cols() {
            return Err(Error::IndexOutOfBounds);
        }
        Ok(ArrayViewMut2 {
            ptr: self.ptr,
            len: self.len,
            shape: [self.rows(), 1],
            strides: self.strides,
            offset: self.offset + col as isize * self.strides[1],
            marker: PhantomData,
        })
    }

    /// Slice a mutable half-open row range.
    pub fn rows_range_mut(&mut self, start: usize, end: usize) -> Result<ArrayViewMut2<'_, T>> {
        if start > end || end > self.rows() {
            return Err(Error::IndexOutOfBounds);
        }
        Ok(ArrayViewMut2 {
            ptr: self.ptr,
            len: self.len,
            shape: [end - start, self.cols()],
            strides: self.strides,
            offset: self.offset + start as isize * self.strides[0],
            marker: PhantomData,
        })
    }

    /// Slice a mutable half-open column range.
    pub fn cols_range_mut(&mut self, start: usize, end: usize) -> Result<ArrayViewMut2<'_, T>> {
        if start > end || end > self.cols() {
            return Err(Error::IndexOutOfBounds);
        }
        Ok(ArrayViewMut2 {
            ptr: self.ptr,
            len: self.len,
            shape: [self.rows(), end - start],
            strides: self.strides,
            offset: self.offset + start as isize * self.strides[1],
            marker: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn linear_index(&self, row: usize, col: usize) -> usize {
        (self.offset + row as isize * self.strides[0] + col as isize * self.strides[1]) as usize
    }
}

#[inline]
pub(crate) fn is_compact_row_major(shape: [usize; 2], strides: [isize; 2]) -> bool {
    shape[0] == 0
        || shape[1] == 0
        || (strides[1] == 1 && (shape[0] <= 1 || strides[0] == shape[1] as isize))
}

impl<T> Index<(usize, usize)> for ArrayView2<'_, T> {
    type Output = T;

    fn index(&self, index: (usize, usize)) -> &Self::Output {
        self.get(index.0, index.1)
            .expect("view index out of bounds")
    }
}

impl<T> Index<(usize, usize)> for ArrayViewMut2<'_, T> {
    type Output = T;

    fn index(&self, index: (usize, usize)) -> &Self::Output {
        self.get(index.0, index.1)
            .expect("view index out of bounds")
    }
}

impl<T> IndexMut<(usize, usize)> for ArrayViewMut2<'_, T> {
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        self.get_mut(index.0, index.1)
            .expect("view index out of bounds")
    }
}

pub(crate) fn validate_view(
    len: usize,
    shape: &[usize],
    strides: &[isize],
    offset: isize,
) -> Result<()> {
    if shape.len() != strides.len() || offset < 0 {
        return Err(Error::InvalidStride);
    }
    if shape.contains(&0) {
        return Ok(());
    }
    let mut min = offset;
    let mut max = offset;
    for (&dim, &stride) in shape.iter().zip(strides) {
        let span = (dim - 1) as isize * stride;
        if span >= 0 {
            max += span;
        } else {
            min += span;
        }
    }
    if min < 0 || max < 0 || max as usize >= len {
        return Err(Error::InvalidStride);
    }
    Ok(())
}
