//! Dynamic-rank row-major arrays and views.

use core::marker::PhantomData;

use crate::error::{Error, Result};
use crate::numeric::Float;
use crate::view2::validate_view;

/// Owned dynamic-rank row-major array.
#[derive(Clone, Debug, PartialEq)]
pub struct ArrayN<T> {
    data: Vec<T>,
    shape: Vec<usize>,
    strides: Vec<isize>,
}

/// Immutable dynamic-rank strided view.
#[derive(Clone, Copy, Debug)]
pub struct ArrayViewN<'a, T> {
    data: &'a [T],
    shape: &'a [usize],
    strides: &'a [isize],
    offset: isize,
}

/// Mutable dynamic-rank strided view.
#[derive(Debug)]
pub struct ArrayViewMutN<'a, T> {
    ptr: *mut T,
    len: usize,
    shape: Vec<usize>,
    strides: Vec<isize>,
    offset: isize,
    marker: PhantomData<&'a mut [T]>,
}

impl<T> ArrayN<T> {
    /// Build an array from row-major data.
    pub fn from_vec(shape: Vec<usize>, data: Vec<T>) -> Result<Self> {
        let expected = checked_len(&shape)?;
        if data.len() != expected {
            return Err(Error::shape(vec![expected], vec![data.len()]));
        }
        let strides = row_major_strides(&shape);
        Ok(Self {
            data,
            shape,
            strides,
        })
    }

    /// Shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Strides in elements.
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the array is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Borrow the backing slice.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Borrow the backing slice mutably.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Immutable dynamic-rank view.
    pub fn view(&self) -> ArrayViewN<'_, T> {
        ArrayViewN {
            data: &self.data,
            shape: &self.shape,
            strides: &self.strides,
            offset: 0,
        }
    }

    /// Mutable dynamic-rank view.
    pub fn view_mut(&mut self) -> ArrayViewMutN<'_, T> {
        ArrayViewMutN {
            ptr: self.data.as_mut_ptr(),
            len: self.data.len(),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            offset: 0,
            marker: PhantomData,
        }
    }

    /// Get an element reference.
    pub fn get(&self, index: &[usize]) -> Option<&T> {
        self.linear_index(index).map(|idx| &self.data[idx])
    }

    /// Get a mutable element reference.
    pub fn get_mut(&mut self, index: &[usize]) -> Option<&mut T> {
        self.linear_index(index).map(|idx| &mut self.data[idx])
    }

    fn linear_index(&self, index: &[usize]) -> Option<usize> {
        if index.len() != self.ndim() {
            return None;
        }
        let mut linear = 0usize;
        for ((&idx, &dim), &stride) in index.iter().zip(&self.shape).zip(&self.strides) {
            if idx >= dim {
                return None;
            }
            linear += idx * stride as usize;
        }
        Some(linear)
    }
}

impl<T: Clone> ArrayN<T> {
    /// Fill a new array with `value`.
    pub fn filled(shape: Vec<usize>, value: T) -> Self {
        let len = shape.iter().product();
        let strides = row_major_strides(&shape);
        Self {
            data: vec![value; len],
            shape,
            strides,
        }
    }
}

impl<T: Float> ArrayN<T> {
    /// Array filled with zeros.
    pub fn zeros(shape: Vec<usize>) -> Self {
        Self::filled(shape, T::zero())
    }

    /// Array filled with ones.
    pub fn ones(shape: Vec<usize>) -> Self {
        Self::filled(shape, T::one())
    }
}

impl<'a, T> ArrayViewN<'a, T> {
    /// Create a checked dynamic-rank view.
    pub fn new(
        data: &'a [T],
        shape: &'a [usize],
        strides: &'a [isize],
        offset: isize,
    ) -> Result<Self> {
        validate_view(data.len(), shape, strides, offset)?;
        Ok(Self {
            data,
            shape,
            strides,
            offset,
        })
    }

    /// Shape.
    pub fn shape(&self) -> &[usize] {
        self.shape
    }

    /// Strides in elements.
    pub fn strides(&self) -> &[isize] {
        self.strides
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Whether the view is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get an element reference.
    pub fn get(&self, index: &[usize]) -> Option<&'a T> {
        self.linear_index(index).map(|idx| &self.data[idx])
    }

    fn linear_index(&self, index: &[usize]) -> Option<usize> {
        if index.len() != self.ndim() {
            return None;
        }
        let mut linear = self.offset;
        for ((&idx, &dim), &stride) in index.iter().zip(self.shape).zip(self.strides) {
            if idx >= dim {
                return None;
            }
            linear += idx as isize * stride;
        }
        (linear >= 0).then_some(linear as usize)
    }
}

impl<'a, T> ArrayViewMutN<'a, T> {
    /// Create a checked mutable dynamic-rank view.
    pub fn new(
        data: &'a mut [T],
        shape: Vec<usize>,
        strides: Vec<isize>,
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

    /// Shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Immutable view over the same region.
    pub fn as_view(&self) -> ArrayViewN<'_, T> {
        ArrayViewN {
            // SAFETY: `ptr` and `len` originate from a valid mutable slice.
            data: unsafe { core::slice::from_raw_parts(self.ptr.cast_const(), self.len) },
            shape: &self.shape,
            strides: &self.strides,
            offset: self.offset,
        }
    }
}

fn checked_len(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or(Error::DimensionTooLarge)
}

fn row_major_strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = vec![1isize; shape.len()];
    let mut acc = 1isize;
    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc *= shape[axis] as isize;
    }
    strides
}
