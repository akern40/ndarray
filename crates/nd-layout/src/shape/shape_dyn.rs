//! Implementation of dynamic shape types.

use core::alloc::Allocator;

use crate::{
    AxisValuesDyn, InsertShapeAxis, RemoveShapeAxis, ReorderShape, ResizeAxis, Shape, ShapeN,
};

/// A shape whose rank is not known at compile time.
///
/// # Example
///
/// ```
/// use nd_layout::{Rank, Ranked, Shape, ShapeDyn};
///
/// let shape = ShapeDyn::from([2, 3, 4]);
/// assert_eq!(shape.ndim(), 3);
/// assert_eq!(shape.axis_len(0), Some(2));
/// assert_eq!(shape.axis_len(1), Some(3));
/// assert_eq!(shape.axis_len(2), Some(4));
///
/// // Note that compile-time information is not available
/// assert_eq!(<<ShapeDyn as Ranked>::NDim as Rank>::N, None);
/// ```
///
/// # See also
///
/// * [`ShapeN`]: A shape with a compile-time known rank.
pub type ShapeDyn = AxisValuesDyn<usize>;

impl<const INLINE: usize, A: Allocator + Default> AxisValuesDyn<usize, INLINE, A> {
    /// Create a dynamic shape from another existing shape.
    ///
    /// This function is mostly useful for converting a shape into a dynamic-rank representation.
    ///
    /// # Example
    ///
    /// ```
    /// use nd_layout::{Shape, ShapeDyn, ShapeN};
    ///
    /// fn erase_rank<S: Shape + ?Sized>(shape: &S) -> ShapeDyn {
    ///     ShapeDyn::from_shape(shape)
    /// }
    ///
    /// let shape_n = ShapeN::new([2, 3, 4]);
    /// let shape = erase_rank(&shape_n);
    ///
    /// assert_eq!(shape.as_slice(), &[2, 3, 4]);
    /// ```
    pub fn from_shape<S: Shape + ?Sized>(shape: &S) -> Self {
        shape.iter_lens().collect()
    }
}

impl<const INLINE: usize, A: Allocator> AxisValuesDyn<usize, INLINE, A> {
    /// Create a dynamic shape from another existing shape using the provided allocator.
    pub fn from_shape_in<S: Shape + ?Sized>(shape: &S, alloc: A) -> Self {
        let mut out = Self::with_capacity_in(shape.ndim(), alloc);
        out.extend(shape.iter_lens());
        out
    }
    /// Try to convert this dynamic shape into a fixed-rank shape with requested rank `N`.
    ///
    /// Returns `None` if `N` does not match the dynamic shape's rank.
    ///
    /// # Example
    ///
    /// ```
    /// use nd_layout::{ShapeDyn, ShapeN};
    ///
    /// let shape = ShapeDyn::from([2, 3, 4]);
    /// let shape_n = shape.try_into_fixed::<3>().unwrap();
    /// assert_eq!(shape_n, ShapeN::new([2, 3, 4]));
    /// assert_eq!(shape.try_into_fixed::<2>(), None);
    /// ```
    pub fn try_into_fixed<const N: usize>(&self) -> Option<ShapeN<N>> {
        let values: [usize; N] = self.as_slice().try_into().ok()?;
        Some(ShapeN::new(values))
    }
}

impl<const INLINE: usize, A: Allocator> Shape for AxisValuesDyn<usize, INLINE, A> {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, usize>>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize> {
        self.as_slice().get(axis).copied()
    }

    fn iter_lens(&self) -> Self::Iter<'_> {
        self.as_slice().iter().copied()
    }
}

impl<const INLINE: usize, A: Allocator> ResizeAxis for AxisValuesDyn<usize, INLINE, A> {
    fn resize_axis(self, axis: usize, len: usize) -> Option<Self> {
        self.with_value(axis, len)
    }
}

impl<const INLINE: usize, A: Allocator> ReorderShape for AxisValuesDyn<usize, INLINE, A> {
    fn reverse_axes(self) -> Self {
        AxisValuesDyn::reverse_values(self)
    }

    fn swap_axes(self, first: usize, second: usize) -> Option<Self> {
        AxisValuesDyn::swap_values(self, first, second)
    }

    fn permute_axes(self, order: &[usize]) -> Option<Self> {
        AxisValuesDyn::permute_values(self, order)
    }
}

impl<const INLINE: usize, A: Allocator> RemoveShapeAxis for AxisValuesDyn<usize, INLINE, A> {
    type Removed = Self;

    fn remove_axis(mut self, axis: usize) -> Option<Self::Removed> {
        self.try_remove(axis)?;
        Some(self)
    }
}

impl<const INLINE: usize, A: Allocator> InsertShapeAxis for AxisValuesDyn<usize, INLINE, A> {
    type Inserted = Self;

    fn insert_axis(mut self, axis: usize, len: usize) -> Option<Self::Inserted> {
        self.try_insert(axis, len).ok()?;
        Some(self)
    }
}
