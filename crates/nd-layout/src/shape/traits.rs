//! Traits for array shapes.

use crate::Ranked;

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
