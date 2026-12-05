use crate::{AxisValuesN, Ranked};

pub trait Strides: Ranked {
    type Iter<'a>: Iterator<Item = isize>
    where
        Self: 'a;

    #[must_use]
    fn axis_stride(&self, axis: usize) -> Option<isize>;

    fn iter(&self) -> Self::Iter<'_>;
}

pub trait WithAxisStride: Strides {
    type Updated: Strides<NDim = Self::NDim>;

    #[must_use]
    fn with_axis_stride(self, axis: usize, stride: isize) -> Option<Self::Updated>;
}

pub type StridesN<const N: usize> = AxisValuesN<isize, N>;

impl<const N: usize> Strides for AxisValuesN<isize, N> {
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

impl<const N: usize> WithAxisStride for AxisValuesN<isize, N> {
    type Updated = Self;

    fn with_axis_stride(self, axis: usize, stride: isize) -> Option<Self::Updated> {
        self.with_value(axis, stride)
    }
}
