//! Axis-length geometry and structural shape transformations.

#[cfg(feature = "alloc")]
use crate::ShapeDyn;
use crate::{AxisValuesN, Ranked};

/// Trait for array shapes: the length of each axis of an array.
pub trait Shape: Ranked + Eq {
    /// The iterator type for the shape.
    type Iter<'a>: Iterator<Item = usize>
    where
        Self: 'a;

    /// Axis length; returns `None` if `axis` is out of bounds.
    ///
    /// # Example
    /// ```
    /// use nd_layout::{Shape, ShapeN};
    ///
    /// let shape = ShapeN::new([2, 3, 4]);
    /// assert_eq!(shape.axis_len(0), Some(2));
    /// assert_eq!(shape.axis_len(1), Some(3));
    /// assert_eq!(shape.axis_len(2), Some(4));
    /// assert_eq!(shape.axis_len(3), None);
    /// ```
    fn axis_len(&self, axis: usize) -> Option<usize>;

    /// Number of elements in the shape, i.e., the product of axis lengths.
    ///
    /// Implementations of this method must account for both zero-length axes and overflow.
    /// If any axis is length zero, the total size is zero.
    /// If the shape is empty, the total size is one.
    /// If the number of elements in the shape is greater than [`usize::MAX`],
    /// returns `None`.
    ///
    /// # Example
    /// ```
    /// use nd_layout::{Shape, ShapeN};
    ///
    /// let shape = ShapeN::new([2, 3, 4]);
    /// assert_eq!(shape.size(), Some(24));
    /// ```
    fn size(&self) -> Option<usize> {
        let mut product = Some(1_usize);
        for len in self.iter_lens() {
            if len == 0 {
                return Some(0);
            }
            if let Some(value) = product {
                product = value.checked_mul(len);
            }
        }
        product
    }

    /// Iterator over the length of each axis, in order from left to right.
    ///
    /// # Example
    /// ```
    /// use nd_layout::{Shape, ShapeN};
    ///
    /// let shape = ShapeN::new([2, 3, 4]);
    /// let mut iter = shape.iter_lens();
    /// assert_eq!(iter.next(), Some(2));
    /// assert_eq!(iter.next(), Some(3));
    /// assert_eq!(iter.next(), Some(4));
    /// assert_eq!(iter.next(), None);
    /// ```
    fn iter_lens(&self) -> Self::Iter<'_>;
}

/// Trait for resizing the length of an axis (e.g., for concatenation).
pub trait ResizeAxis: Shape + Sized {
    /// Resize a single axis to a new length.
    ///
    /// Returns `None` if `axis` is out of bounds.
    ///
    /// # Example
    /// ```
    /// use nd_layout::{ResizeAxis, ShapeN};
    ///
    /// let shape = ShapeN::new([2, 3, 4]);
    ///
    /// assert_eq!(
    ///     shape.resize_axis(1, 5),
    ///     Some(ShapeN::new([2, 5, 4]))
    /// );
    /// assert_eq!(shape.resize_axis(3, 5), None);
    /// ```
    #[must_use]
    fn resize_axis(self, axis: usize, len: usize) -> Option<Self>;
}

/// Trait for reordering the axes of a shape.
pub trait ReorderShape: Shape + Sized {
    /// Reverse a shape's axes.
    ///
    /// # Example
    /// ```
    /// use nd_layout::{ReorderShape, ShapeN};
    ///
    /// let shape = ShapeN::new([2, 3, 4]);
    ///
    /// assert_eq!(shape.reverse_axes(), ShapeN::new([4, 3, 2]));
    /// ```
    #[must_use]
    fn reverse_axes(self) -> Self;

    /// Swap two axes; returns `None` if either provided axis is out of bounds.
    ///
    /// # Example
    /// ```
    /// use nd_layout::{ReorderShape, ShapeN};
    ///
    /// let shape = ShapeN::new([2, 3, 4]);
    ///
    /// assert_eq!(shape.swap_axes(0, 1), Some(ShapeN::new([3, 2, 4])));
    /// assert_eq!(shape.swap_axes(3, 4), None);
    /// ```
    #[must_use]
    fn swap_axes(self, first: usize, second: usize) -> Option<Self>;

    /// Permute axes: the output axis `i` will have length `self[order[i]]`.
    ///
    /// Returns `None` if the order is an invalid permutation of `0..self.ndim()`.
    ///
    /// # Example
    /// ```
    /// use nd_layout::{ReorderShape, ShapeN};
    ///
    /// let shape = ShapeN::new([2, 3, 4]);
    ///
    /// assert_eq!(shape.permute_axes(&[2, 0, 1]), Some(ShapeN::new([4, 2, 3])));
    /// assert_eq!(shape.permute_axes(&[3, 4, 5]), None);
    /// ```
    #[must_use]
    fn permute_axes(self, order: &[usize]) -> Option<Self>;
}

/// Trait for removing an axis from a shape.
pub trait RemoveShapeAxis: Shape {
    /// The type of the shape with the axis removed.
    type Removed: Shape;

    /// Remove an axis from a shape; returns `None` if `axis` is out of bounds.
    ///
    /// # Example
    /// ```
    /// use nd_layout::{RemoveShapeAxis, ShapeN};
    ///
    /// let shape = ShapeN::new([2, 3, 4]);
    ///
    /// assert_eq!(shape.remove_axis(0), Some(ShapeN::new([3, 4])));
    /// assert_eq!(shape.remove_axis(3), None);
    /// ```
    #[must_use]
    fn remove_axis(self, axis: usize) -> Option<Self::Removed>;
}

/// Trait for inserting an axis from a shape.
pub trait InsertShapeAxis: Shape {
    /// The type of the shape with the axis inserted.
    type Inserted: Shape;

    /// Insert a new axis in a shape.
    ///
    /// The new axis is inserted right before `axis`, i.e., `axis = 0` will
    /// prepend a new axis and `axis = self.ndim()` will append a new axis.
    /// Returns `None` if `axis` is out of bounds.
    ///
    /// # Example
    /// ```
    /// use nd_layout::{InsertShapeAxis, ShapeN};
    ///
    /// let shape = ShapeN::new([2, 3, 4]);
    ///
    /// assert_eq!(shape.insert_axis(0, 5), Some(ShapeN::new([5, 2, 3, 4])));
    /// assert_eq!(shape.insert_axis(4, 5), None);
    /// ```
    #[must_use]
    fn insert_axis(self, axis: usize, len: usize) -> Option<Self::Inserted>;
}

/// A shape whose rank (`N`) is known at compile time.
///
/// # See also
///
/// * [`ShapeDyn`]: A shape whose rank is not known at compile time.
pub type ShapeN<const N: usize> = AxisValuesN<usize, N>;

impl<const N: usize> ShapeN<N> {
    /// Try to convert another shape into a fixed-rank shape.
    ///
    /// Returns `None` if the shape's rank does not match `N`.
    ///
    /// # Example
    /// ```
    /// # #[cfg(feature = "alloc")]
    /// # {
    /// use nd_layout::{ShapeDyn, ShapeN};
    ///
    /// let dyn_shape = ShapeDyn::from([2, 3, 4]);
    /// let shape = ShapeN::<3>::try_from_shape(&dyn_shape);
    ///
    /// assert_eq!(shape, Some(ShapeN::new([2, 3, 4])));
    /// # }
    /// ```
    pub fn try_from_shape<S: Shape + ?Sized>(shape: &S) -> Option<Self> {
        if shape.ndim() != N {
            return None;
        }
        let mut values = [0; N];
        let mut iter = shape.iter_lens();
        for slot in &mut values {
            *slot = iter.next()?;
        }
        if iter.next().is_some() {
            return None;
        }
        Some(Self::new(values))
    }

    /// Convert the fixed-rank shape into a dynamic-rank shape.
    ///
    /// # Example
    /// ```
    /// use nd_layout::ShapeN;
    ///
    /// let shape = ShapeN::<3>::new([2, 3, 4]);
    /// let dyn_shape = shape.into_dyn();
    /// assert_eq!(dyn_shape.as_slice(), &[2, 3, 4]);
    /// ```
    #[cfg(feature = "alloc")]
    pub fn into_dyn(self) -> ShapeDyn {
        ShapeDyn::new(self.as_array())
    }

    /// Remove an axis from the fixed-rank shape, returning a new fixed-rank shape
    /// with one fewer axis.
    ///
    /// Returns `None` if `axis` is out of bounds.
    ///
    /// Machinery for [`RemoveShapeAxis::remove_axis`].
    fn remove_axis_into<const M: usize>(self, axis: usize) -> Option<ShapeN<M>> {
        if axis >= N {
            return None;
        }
        let mut values = [0; M];
        let src = self.as_array();
        values.get_mut(..axis)?.copy_from_slice(src.get(..axis)?);
        values
            .get_mut(axis..)?
            .copy_from_slice(src.get(axis + 1..)?);
        Some(ShapeN::new(values))
    }

    /// Add an axis to the fixed-rank shape, returning a new fixed-rank shape
    /// with one more axis.
    ///
    /// Returns `None` if `axis` is out of bounds.
    ///
    /// Machinery for [`InsertShapeAxis::insert_axis`].
    fn insert_axis_into<const M: usize>(self, axis: usize, len: usize) -> Option<ShapeN<M>> {
        if axis > N {
            return None;
        }
        let mut values = [len; M];
        for (src_idx, &src_len) in self.as_array().iter().enumerate() {
            let dst_idx = if src_idx < axis { src_idx } else { src_idx + 1 };
            *values.get_mut(dst_idx)? = src_len;
        }
        Some(ShapeN::new(values))
    }
}

impl<const N: usize> ResizeAxis for ShapeN<N> {
    fn resize_axis(self, axis: usize, len: usize) -> Option<Self> {
        self.with_value(axis, len)
    }
}

impl<const N: usize> ReorderShape for ShapeN<N> {
    fn reverse_axes(self) -> Self {
        AxisValuesN::reverse_values(self)
    }

    fn swap_axes(self, first: usize, second: usize) -> Option<Self> {
        AxisValuesN::swap_values(self, first, second)
    }

    fn permute_axes(self, order: &[usize]) -> Option<Self> {
        AxisValuesN::permute_values(self, order)
    }
}

macro_rules! impl_shape_rank_step {
    ($(($higher:literal, $lower:literal)),* $(,)?) => {
        $(
            impl RemoveShapeAxis for ShapeN<$higher> {
                type Removed = ShapeN<$lower>;

                fn remove_axis(self, axis: usize) -> Option<Self::Removed> {
                    self.remove_axis_into(axis)
                }
            }

            impl InsertShapeAxis for ShapeN<$lower> {
                type Inserted = ShapeN<$higher>;

                fn insert_axis(self, axis: usize, len: usize) -> Option<Self::Inserted> {
                    self.insert_axis_into(axis, len)
                }
            }
        )*
    };
}

// Implement RemoveShapeAxis and InsertShapeAxis for consecutive rank steps.
//
// Can be replaced with generic impl once/if const generics support arithmetic.
impl_shape_rank_step!(
    (1, 0),
    (2, 1),
    (3, 2),
    (4, 3),
    (5, 4),
    (6, 5),
    (7, 6),
    (8, 7),
    (9, 8),
    (10, 9),
    (11, 10),
    (12, 11),
);

impl<const N: usize> Shape for AxisValuesN<usize, N> {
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

impl<S: Shape + ?Sized> Shape for &S {
    type Iter<'a>
        = S::Iter<'a>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize> {
        (**self).axis_len(axis)
    }

    fn size(&self) -> Option<usize> {
        (**self).size()
    }

    fn iter_lens(&self) -> Self::Iter<'_> {
        (**self).iter_lens()
    }
}
