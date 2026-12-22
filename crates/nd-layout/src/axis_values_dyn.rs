use core::alloc::Allocator;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::ops::{Index, IndexMut};

use alloc::alloc::Global;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use smallvec::SmallVec;

use crate::{AxisValuesN, DynRank, Ranked};

/// A dynamically-sized array of axis values, storing up to `INLINE` elements inline.
///
/// This struct is used as the base for both shapes (defined here)
/// and strides (defined in `nd-strided`).
///
/// # See also
/// * [`AxisValuesN`]: A fixed-size array of axis values.
#[derive(Clone)]
pub struct AxisValuesDyn<T, const INLINE: usize = 4, A: Allocator = Global> {
    values: SmallVec<T, INLINE, A>,
}

impl<T: fmt::Debug, const INLINE: usize, A: Allocator> fmt::Debug for AxisValuesDyn<T, INLINE, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AxisValuesDyn")
            .field("values", &self.values)
            .finish()
    }
}

impl<T: PartialEq, const INLINE: usize, A: Allocator> PartialEq for AxisValuesDyn<T, INLINE, A> {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl<T: Eq, const INLINE: usize, A: Allocator> Eq for AxisValuesDyn<T, INLINE, A> {}

impl<T: Hash, const INLINE: usize, A: Allocator> Hash for AxisValuesDyn<T, INLINE, A> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.values.hash(state);
    }
}

impl<T, const INLINE: usize, A: Allocator> AxisValuesDyn<T, INLINE, A> {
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
        self.values.as_ref()
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        self.values.as_mut()
    }

    /// Deconstructs the axis values into an allocated slice.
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
    pub fn into_boxed_slice(self) -> Box<[T], A> {
        self.values.into()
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
    pub fn permute_values(mut self, order: &[usize]) -> Option<Self> {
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

            let mut visited = 0_usize;
            for start in 0..ndim {
                if (visited & (1_usize << start)) != 0 {
                    continue;
                }
                let mut cur = start;
                loop {
                    visited |= 1_usize << cur;
                    let next = *order.get(cur)?;
                    if next == start {
                        break;
                    }
                    self.values.swap(cur, next);
                    cur = next;
                }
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

            for start in 0..ndim {
                if !*seen.get(start)? {
                    continue;
                }
                let mut cur = start;
                loop {
                    *seen.get_mut(cur)? = false;
                    let next = *order.get(cur)?;
                    if next == start {
                        break;
                    }
                    self.values.swap(cur, next);
                    cur = next;
                }
            }
        }

        Some(self)
    }
}

impl<T: Clone, const INLINE: usize> AxisValuesDyn<T, INLINE, Global> {
    pub fn new(values: &[T]) -> Self {
        Self {
            values: SmallVec::from(values),
        }
    }
}

impl<T: Clone, const INLINE: usize> From<&[T]> for AxisValuesDyn<T, INLINE, Global> {
    fn from(values: &[T]) -> Self {
        Self::new(values)
    }
}

impl<T, const N: usize, const INLINE: usize> From<[T; N]> for AxisValuesDyn<T, INLINE, Global> {
    fn from(values: [T; N]) -> Self {
        Self {
            values: SmallVec::from(values),
        }
    }
}

impl<T: Clone, const N: usize, const INLINE: usize> From<AxisValuesN<T, N>>
    for AxisValuesDyn<T, INLINE, Global>
{
    fn from(values: AxisValuesN<T, N>) -> Self {
        Self::new(values.as_slice())
    }
}

impl<T, const INLINE: usize> From<Box<[T]>> for AxisValuesDyn<T, INLINE, Global> {
    fn from(values: Box<[T]>) -> Self {
        Self {
            values: SmallVec::from(values),
        }
    }
}

impl<T, const INLINE: usize> From<Vec<T>> for AxisValuesDyn<T, INLINE, Global> {
    fn from(values: Vec<T>) -> Self {
        Self {
            values: SmallVec::from(values),
        }
    }
}

impl<T, const INLINE: usize, A: Allocator> AsRef<[T]> for AxisValuesDyn<T, INLINE, A> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const INLINE: usize, A: Allocator> Ranked for AxisValuesDyn<T, INLINE, A> {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.values.len()
    }
}

impl<T, const INLINE: usize, A: Allocator> Index<usize> for AxisValuesDyn<T, INLINE, A>
where
    [T]: Index<usize>,
{
    type Output = <[T] as Index<usize>>::Output;

    fn index(&self, index: usize) -> &Self::Output {
        self.values.index(index)
    }
}

impl<T, const INLINE: usize, A: Allocator> IndexMut<usize> for AxisValuesDyn<T, INLINE, A>
where
    [T]: IndexMut<usize>,
{
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        self.values.index_mut(index)
    }
}
