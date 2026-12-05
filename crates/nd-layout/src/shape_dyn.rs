use crate::{AxisValuesDyn, Shape, WithAxisLen};

pub type ShapeDyn = AxisValuesDyn<usize>;

impl Shape for AxisValuesDyn<usize> {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, usize>>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize> {
        self.as_slice().get(axis).copied()
    }

    fn iter(&self) -> Self::Iter<'_> {
        self.as_slice().iter().copied()
    }
}

impl WithAxisLen for AxisValuesDyn<usize> {
    type Updated = Self;

    fn with_axis_len(self, axis: usize, len: usize) -> Option<Self::Updated> {
        self.with_value(axis, len)
    }
}
