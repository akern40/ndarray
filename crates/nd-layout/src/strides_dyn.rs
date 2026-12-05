use crate::{AxisValuesDyn, Strides, WithAxisStride};

pub type StridesDyn = AxisValuesDyn<isize>;

impl Strides for AxisValuesDyn<isize> {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, isize>>
    where
        Self: 'a;

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.as_slice().get(axis).copied()
    }

    fn iter(&self) -> Self::Iter<'_> {
        self.as_slice().iter().copied()
    }
}

impl WithAxisStride for AxisValuesDyn<isize> {
    type Updated = Self;

    fn with_axis_stride(self, axis: usize, stride: isize) -> Option<Self::Updated> {
        self.with_value(axis, stride)
    }
}
