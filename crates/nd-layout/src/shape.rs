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
    fn axis_len(&self, axis: usize) -> Option<usize>;

    /// Number of elements in the shape, i.e., the product of axis lengths.
    ///
    /// If the number of elements in the shape is greater than [`usize::MAX`],
    /// returns `None`.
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

    /// Iterator over the length of each axis.
    fn iter_lens(&self) -> Self::Iter<'_>;
}

/// Trait for resizing the length of an axis (e.g., for concatenation).
pub trait ResizeAxis: Shape {
    /// The type of the shape with the resized axis.
    type Resized: Shape<NDim = Self::NDim>;

    /// Resize a single axis to a new length.
    ///
    /// Returns `None` if `axis` is out of bounds.
    fn resize_axis(self, axis: usize, len: usize) -> Option<Self::Resized>;
}

/// Trait for reordering the axes of a shape.
pub trait ReorderShape: Shape {
    /// The type of the shape with the reordered axes.
    type Reordered: Shape<NDim = Self::NDim>;

    /// Reverse a shape's axes.
    fn reverse_axes(self) -> Self::Reordered;

    /// Swap two axes; returns `None` if either provided axis is out of bounds.
    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered>;

    /// Permute two axes; returns `None` if the order is an invalid permutation.
    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered>;
}

/// Trait for removing an axis from a shape.
pub trait RemoveShapeAxis: Shape {
    /// The type of the shape with the axis removed.
    type Removed: Shape;

    /// Remove an axis from a shape; returns `None` if `axis` is out of bounds.
    fn remove_axis(self, axis: usize) -> Option<Self::Removed>;
}

/// Trait for inserting an axis from a shape.
pub trait InsertShapeAxis: Shape {
    /// The type of the shape with the axis inserted.
    type Inserted: Shape;

    /// Insert a new axis in a shape.
    ///
    /// The new axis is inserted right before `axis`, i.e., `axis = 0` will
    /// prepend a new axis. Returns `None` if `axis` is out of bounds.
    fn insert_axis(self, axis: usize, len: usize) -> Option<Self::Inserted>;
}

pub trait TryFromAxisLens: Shape + Sized {
    fn try_from_fn<F: FnMut(usize) -> Option<usize>>(ndim: usize, f: F) -> Option<Self>;
}

pub type ShapeN<const N: usize> = AxisValuesN<usize, N>;

impl<const N: usize> TryFromAxisLens for ShapeN<N> {
    #[inline]
    fn try_from_fn<F: FnMut(usize) -> Option<usize>>(ndim: usize, mut f: F) -> Option<Self> {
        if ndim != N {
            return None;
        }
        let mut out = [0; N];
        for (axis, dst) in out.iter_mut().enumerate() {
            *dst = f(axis)?;
        }
        Some(Self::new(out))
    }
}

impl<const N: usize> ShapeN<N> {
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

    #[cfg(feature = "alloc")]
    pub fn into_dyn(self) -> ShapeDyn {
        ShapeDyn::new(self.as_array())
    }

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
    type Resized = Self;

    fn resize_axis(self, axis: usize, len: usize) -> Option<Self::Resized> {
        self.with_value(axis, len)
    }
}

impl<const N: usize> ReorderShape for ShapeN<N> {
    type Reordered = Self;

    fn reverse_axes(self) -> Self::Reordered {
        AxisValuesN::reverse_values(self)
    }

    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered> {
        AxisValuesN::swap_values(self, first, second)
    }

    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered> {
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
