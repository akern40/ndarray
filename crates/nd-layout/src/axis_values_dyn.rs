use core::ops::{Index, IndexMut};

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::{AxisValuesN, DynRank, Ranked};

/// An allocated, dynamically-sized array of axis values.
///
/// This struct is used as the base for both shapes (defined here)
/// and strides (defined in `nd-strided`).
///
/// # See also
/// * [`AxisValuesN`]: A fixed-size array of axis values.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AxisValuesDyn<T> {
    values: Box<[T]>,
}

impl<T> AxisValuesDyn<T> {
    /// Returns the axis values as a slice.
    ///
    /// # Example
    /// ```
    /// use nd_layout::ShapeDyn;
    ///
    /// let base = [2, 3, 4];
    /// let shape = ShapeDyn::new(&base);
    /// assert_eq!(shape.as_slice(), &base[..]);
    /// ```
    pub fn as_slice(&self) -> &[T] {
        &self.values
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// Deconstructs the axis values into the underlying allocated slice.
    ///
    /// # Example
    /// ```
    /// use nd_layout::ShapeDyn;
    ///
    /// let shape = ShapeDyn::from([2, 3, 4]);
    /// let values = shape.into_boxed_slice();
    ///
    /// assert_eq!(values.as_ref(), &[2, 3, 4]);
    /// ```
    pub fn into_boxed_slice(self) -> Box<[T]> {
        self.values
    }

    /// Assigns an value to the given axis; returns `None` if the axis is out-of-bounds.
    ///
    /// # Example
    /// ```
    /// use nd_layout::ShapeDyn;
    ///
    /// let shape = ShapeDyn::from([2, 3, 4]);
    /// let shape = shape.with_value(0, 1).unwrap();
    /// assert_eq!(shape[0], 1);
    /// ```
    pub fn with_value(mut self, axis: usize, value: T) -> Option<Self> {
        let slot = self.values.get_mut(axis)?;
        *slot = value;
        Some(self)
    }
}

impl<T: Clone> AxisValuesDyn<T> {
    pub fn new(values: &[T]) -> Self {
        Self {
            values: values.into(),
        }
    }
}

impl<T: Clone> From<&[T]> for AxisValuesDyn<T> {
    fn from(values: &[T]) -> Self {
        Self::new(values)
    }
}

impl<T, const N: usize> From<[T; N]> for AxisValuesDyn<T> {
    fn from(values: [T; N]) -> Self {
        Self {
            values: Vec::from(values).into_boxed_slice(),
        }
    }
}

impl<T: Clone, const N: usize> From<AxisValuesN<T, N>> for AxisValuesDyn<T> {
    fn from(values: AxisValuesN<T, N>) -> Self {
        Self::new(values.as_slice())
    }
}

impl<T> From<Box<[T]>> for AxisValuesDyn<T> {
    fn from(values: Box<[T]>) -> Self {
        Self { values }
    }
}

impl<T> From<Vec<T>> for AxisValuesDyn<T> {
    fn from(values: Vec<T>) -> Self {
        Self {
            values: values.into_boxed_slice(),
        }
    }
}

impl<T> AsRef<[T]> for AxisValuesDyn<T> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> Ranked for AxisValuesDyn<T> {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.values.len()
    }
}

impl<T> Index<usize> for AxisValuesDyn<T>
where
    [T]: Index<usize>,
{
    type Output = <[T] as Index<usize>>::Output;

    fn index(&self, index: usize) -> &Self::Output {
        self.values.index(index)
    }
}

impl<T> IndexMut<usize> for AxisValuesDyn<T>
where
    [T]: IndexMut<usize>,
{
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        self.values.index_mut(index)
    }
}

impl<T: Clone> AxisValuesDyn<T> {
    /// Reverses the order of the values.
    ///
    /// # Example
    /// ```
    /// use nd_layout::ShapeDyn;
    ///
    /// let values = ShapeDyn::from([1, 2, 3]);
    /// let reversed = values.reverse_values();
    /// assert_eq!(reversed.as_slice(), &[3, 2, 1]);
    /// ```
    #[must_use]
    pub fn reverse_values(mut self) -> Self {
        self.values.reverse();
        self
    }

    /// Swaps the values of the given axes.
    ///
    /// Returns `None` if either axis is out of bounds.
    ///
    /// # Example
    /// ```
    /// use nd_layout::ShapeDyn;
    ///
    /// let values = ShapeDyn::from([1, 2, 3]);
    /// let swapped = values.swap_values(0, 1).unwrap();
    /// assert_eq!(swapped.as_slice(), &[2, 1, 3]);
    /// ```
    pub fn swap_values(mut self, first: usize, second: usize) -> Option<Self> {
        let ndim = self.values.len();
        if first >= ndim || second >= ndim {
            return None;
        }
        self.values.swap(first, second);
        Some(self)
    }

    /// Permutes the axes with the given order; returns `None` if the order is not a valid permutation.
    ///
    /// # Example
    /// ```
    /// use nd_layout::ShapeDyn;
    ///
    /// let values = ShapeDyn::from([1, 2, 3]);
    /// let permuted = values.permute_values(&[2, 0, 1]).unwrap();
    /// assert_eq!(permuted.as_slice(), &[3, 1, 2]);
    /// ```
    pub fn permute_values(self, order: &[usize]) -> Option<Self> {
        let ndim = self.values.len();
        if order.len() != ndim {
            return None;
        }
        if ndim <= usize::BITS as usize {
            let mut seen = 0_usize;
            for &source in order {
                if source >= ndim {
                    return None;
                }
                let bit = 1_usize << source;
                if (seen & bit) != 0 {
                    return None;
                }
                seen |= bit;
            }
        } else {
            let mut seen = vec![false; ndim];
            for &source in order {
                let slot = seen.get_mut(source)?;
                if *slot {
                    return None;
                }
                *slot = true;
            }
        }

        let mut permuted = Vec::with_capacity(ndim);
        for &source in order {
            permuted.push(self.values.get(source)?.clone());
        }
        Some(Self {
            values: permuted.into_boxed_slice(),
        })
    }
}
