//! Implementation of fixed-rank shape types.

#[cfg(feature = "alloc")]
use crate::ShapeDyn;
use crate::{AxisValuesN, InsertShapeAxis, RemoveShapeAxis, ReorderShape, ResizeAxis, Shape};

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
