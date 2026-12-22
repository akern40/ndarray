//! Implementation of dynamic shape types.

use alloc::vec::Vec;

use crate::{
    AxisValuesDyn, InsertShapeAxis, Ranked, RemoveShapeAxis, ReorderShape, ResizeAxis, Shape,
    ShapeN,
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

impl ShapeDyn {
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
        let mut values = Vec::with_capacity(shape.ndim());
        values.extend(shape.iter_lens());
        Self::from(values)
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

impl Shape for AxisValuesDyn<usize> {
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

impl ResizeAxis for ShapeDyn {
    fn resize_axis(self, axis: usize, len: usize) -> Option<Self> {
        self.with_value(axis, len)
    }
}

impl ReorderShape for ShapeDyn {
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

impl RemoveShapeAxis for ShapeDyn {
    type Removed = Self;

    fn remove_axis(self, axis: usize) -> Option<Self::Removed> {
        if axis >= self.ndim() {
            return None;
        }
        let mut values = Vec::from(self.into_boxed_slice());
        values.remove(axis);
        Some(Self::from(values))
    }
}

impl InsertShapeAxis for ShapeDyn {
    type Inserted = Self;

    fn insert_axis(self, axis: usize, len: usize) -> Option<Self::Inserted> {
        let src = self.as_slice();
        if axis > src.len() {
            return None;
        }
        let mut values = Vec::with_capacity(src.len() + 1);
        values.extend_from_slice(src.get(..axis)?);
        values.push(len);
        values.extend_from_slice(src.get(axis..)?);
        Some(Self::from(values))
    }
}
