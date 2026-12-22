use core::alloc::Allocator;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::iter::FusedIterator;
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

/// Owning iterator over the elements of an [`AxisValuesDyn`].
pub struct AxisValuesDynIntoIter<T, const INLINE: usize = 4, A: Allocator = Global> {
    inner: smallvec::IntoIter<T, INLINE, A>,
}

impl<T: fmt::Debug, const INLINE: usize, A: Allocator> fmt::Debug
    for AxisValuesDynIntoIter<T, INLINE, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("AxisValuesDynIntoIter")
            .field(&self.inner)
            .finish()
    }
}

impl<T, const INLINE: usize, A: Allocator> Iterator for AxisValuesDynIntoIter<T, INLINE, A> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<T, const INLINE: usize, A: Allocator> DoubleEndedIterator
    for AxisValuesDynIntoIter<T, INLINE, A>
{
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back()
    }
}

impl<T, const INLINE: usize, A: Allocator> ExactSizeIterator
    for AxisValuesDynIntoIter<T, INLINE, A>
{
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<T, const INLINE: usize, A: Allocator> FusedIterator for AxisValuesDynIntoIter<T, INLINE, A> {}

impl<T: fmt::Debug, const INLINE: usize, A: Allocator> fmt::Debug for AxisValuesDyn<T, INLINE, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AxisValuesDyn")
            .field("values", &self.values)
            .finish()
    }
}

impl<T, U, const INLINE: usize, const OTHER_INLINE: usize, A: Allocator, B: Allocator>
    PartialEq<AxisValuesDyn<U, OTHER_INLINE, B>> for AxisValuesDyn<T, INLINE, A>
where
    T: PartialEq<U>,
{
    fn eq(&self, other: &AxisValuesDyn<U, OTHER_INLINE, B>) -> bool {
        self.values == other.values
    }
}

impl<T: Eq, const INLINE: usize, A: Allocator> Eq for AxisValuesDyn<T, INLINE, A> {}

impl<T: Hash, const INLINE: usize, A: Allocator> Hash for AxisValuesDyn<T, INLINE, A> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.values.hash(state);
    }
}

impl<T, const INLINE: usize, A: Allocator + Default> Default for AxisValuesDyn<T, INLINE, A> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T, const INLINE: usize, A: Allocator + Default> AxisValuesDyn<T, INLINE, A> {
    /// Creates an empty `AxisValuesDyn` with rank 0.
    #[must_use]
    pub fn empty() -> Self {
        Self::empty_in(A::default())
    }

    /// Creates an empty `AxisValuesDyn` with at least the specified capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_in(capacity, A::default())
    }
}

impl<T: Clone, const INLINE: usize, A: Allocator + Default> AxisValuesDyn<T, INLINE, A> {
    pub fn new(values: &[T]) -> Self {
        Self::new_in(values, A::default())
    }

    /// Creates an `AxisValuesDyn` of length `len` filled with clones of `value`.
    #[must_use]
    pub fn from_elem(value: T, len: usize) -> Self {
        Self::from_elem_in(value, len, A::default())
    }
}

impl<T: Clone, const INLINE: usize, A: Allocator> AxisValuesDyn<T, INLINE, A> {
    /// Creates an `AxisValuesDyn` from a slice using the provided allocator.
    #[must_use]
    pub fn new_in(values: &[T], alloc: A) -> Self {
        let mut out = Self::with_capacity_in(values.len(), alloc);
        out.values.extend(values.iter().cloned());
        out
    }

    /// Creates an `AxisValuesDyn` of length `len` filled with clones of `value`
    /// using the provided allocator.
    #[must_use]
    pub fn from_elem_in(value: T, len: usize, alloc: A) -> Self {
        let mut out = Self::with_capacity_in(len, alloc);
        out.values.resize(len, value);
        out
    }
}

impl<T, const INLINE: usize, A: Allocator> AxisValuesDyn<T, INLINE, A> {
    /// Creates an empty `AxisValuesDyn` using the provided allocator.
    #[must_use]
    pub const fn empty_in(alloc: A) -> Self {
        Self {
            values: SmallVec::new_in(alloc),
        }
    }

    /// Creates an empty `AxisValuesDyn` with at least the specified capacity
    /// using the provided allocator.
    #[must_use]
    pub fn with_capacity_in(capacity: usize, alloc: A) -> Self {
        Self {
            values: SmallVec::with_capacity_in(capacity, alloc),
        }
    }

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

    /// Returns the axis values as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.values.as_mut()
    }

    /// Returns an iterator over the axis values.
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.as_slice().iter()
    }

    /// Returns a mutable iterator over the axis values.
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.as_mut_slice().iter_mut()
    }

    /// Appends a value to the end.
    pub fn push(&mut self, value: T) {
        self.values.push(value);
    }

    /// Removes and returns the last value, or `None` if empty.
    pub fn pop(&mut self) -> Option<T> {
        self.values.pop()
    }

    /// Inserts `value` before `axis`.
    ///
    /// Returns `Err(value)` if `axis > self.ndim()`.
    pub fn try_insert(&mut self, axis: usize, value: T) -> Result<(), T> {
        if axis > self.values.len() {
            return Err(value);
        }
        self.values.insert(axis, value);
        Ok(())
    }

    /// Removes and returns the value at `axis`, or `None` if out of bounds.
    pub fn try_remove(&mut self, axis: usize) -> Option<T> {
        if axis >= self.values.len() {
            return None;
        }
        Some(self.values.remove(axis))
    }

    /// Shortens the values, keeping the first `len` elements.
    pub fn truncate(&mut self, len: usize) {
        self.values.truncate(len);
    }

    /// Removes all values.
    pub fn clear(&mut self) {
        self.values.clear();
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

impl<T: Clone, const INLINE: usize, A: Allocator + Default> From<&[T]>
    for AxisValuesDyn<T, INLINE, A>
{
    fn from(values: &[T]) -> Self {
        Self::new(values)
    }
}

impl<T, const N: usize, const INLINE: usize, A: Allocator + Default> From<[T; N]>
    for AxisValuesDyn<T, INLINE, A>
{
    fn from(values: [T; N]) -> Self {
        let mut out = Self::with_capacity(N);
        out.values.extend(values);
        out
    }
}

impl<T: Clone, const N: usize, const INLINE: usize, A: Allocator + Default> From<AxisValuesN<T, N>>
    for AxisValuesDyn<T, INLINE, A>
{
    fn from(values: AxisValuesN<T, N>) -> Self {
        Self::new(values.as_slice())
    }
}

impl<T, const INLINE: usize, A: Allocator + Default, B: Allocator> From<Box<[T], B>>
    for AxisValuesDyn<T, INLINE, A>
{
    fn from(values: Box<[T], B>) -> Self {
        let mut out = Self::with_capacity(values.len());
        out.values.extend(values.into_vec());
        out
    }
}

impl<T, const INLINE: usize, A: Allocator + Default, B: Allocator> From<Vec<T, B>>
    for AxisValuesDyn<T, INLINE, A>
{
    fn from(values: Vec<T, B>) -> Self {
        let mut out = Self::with_capacity(values.len());
        out.values.extend(values);
        out
    }
}

impl<T, const N: usize, const INLINE: usize, A: Allocator> TryFrom<AxisValuesDyn<T, INLINE, A>>
    for [T; N]
{
    type Error = AxisValuesDyn<T, INLINE, A>;

    fn try_from(value: AxisValuesDyn<T, INLINE, A>) -> Result<Self, Self::Error> {
        value
            .values
            .try_into()
            .map_err(|values| AxisValuesDyn { values })
    }
}

impl<T, const N: usize, const INLINE: usize, A: Allocator> TryFrom<AxisValuesDyn<T, INLINE, A>>
    for AxisValuesN<T, N>
{
    type Error = AxisValuesDyn<T, INLINE, A>;

    fn try_from(value: AxisValuesDyn<T, INLINE, A>) -> Result<Self, Self::Error> {
        let array: [T; N] = value.try_into()?;
        Ok(Self::new(array))
    }
}

impl<T, const INLINE: usize, A: Allocator + Default> FromIterator<T>
    for AxisValuesDyn<T, INLINE, A>
{
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let mut out = Self::with_capacity(lower);
        out.values.extend(iter);
        out
    }
}

impl<T, const INLINE: usize, A: Allocator> Extend<T> for AxisValuesDyn<T, INLINE, A> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        self.values.extend(iter);
    }
}

impl<T, const INLINE: usize, A: Allocator> IntoIterator for AxisValuesDyn<T, INLINE, A> {
    type Item = T;
    type IntoIter = AxisValuesDynIntoIter<T, INLINE, A>;

    fn into_iter(self) -> Self::IntoIter {
        AxisValuesDynIntoIter {
            inner: self.values.into_iter(),
        }
    }
}

impl<'a, T, const INLINE: usize, A: Allocator> IntoIterator for &'a AxisValuesDyn<T, INLINE, A> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T, const INLINE: usize, A: Allocator> IntoIterator
    for &'a mut AxisValuesDyn<T, INLINE, A>
{
    type Item = &'a mut T;
    type IntoIter = core::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

impl<T, const INLINE: usize, A: Allocator> AsRef<[T]> for AxisValuesDyn<T, INLINE, A> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const INLINE: usize, A: Allocator> AsMut<[T]> for AxisValuesDyn<T, INLINE, A> {
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T, const INLINE: usize, A: Allocator> Ranked for AxisValuesDyn<T, INLINE, A> {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.values.len()
    }
}

impl<T, I, const INLINE: usize, A: Allocator> Index<I> for AxisValuesDyn<T, INLINE, A>
where
    [T]: Index<I>,
{
    type Output = <[T] as Index<I>>::Output;

    fn index(&self, index: I) -> &Self::Output {
        self.as_slice().index(index)
    }
}

impl<T, I, const INLINE: usize, A: Allocator> IndexMut<I> for AxisValuesDyn<T, INLINE, A>
where
    [T]: IndexMut<I>,
{
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        self.as_mut_slice().index_mut(index)
    }
}
