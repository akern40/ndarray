use crate::{AxisValuesN, ConstRank, DynRank, Ranked};

pub trait Strides: Ranked {
    type Iter<'a>: Iterator<Item = isize>
    where
        Self: 'a;

    #[must_use]
    fn axis_stride(&self, axis: usize) -> Option<isize>;

    fn iter_strides(&self) -> Self::Iter<'_>;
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

    fn iter_strides(&self) -> Self::Iter<'_> {
        self.as_slice().iter().copied()
    }
}

impl<const N: usize> Ranked for [isize; N] {
    type NDim = ConstRank<N>;

    fn ndim(&self) -> usize {
        N
    }
}

impl<const N: usize> Strides for [isize; N] {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, isize>>
    where
        Self: 'a;

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.get(axis).copied()
    }

    fn iter_strides(&self) -> Self::Iter<'_> {
        self.as_slice().iter().copied()
    }
}

impl Ranked for [isize] {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.len()
    }
}

impl Strides for [isize] {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, isize>>
    where
        Self: 'a;

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.get(axis).copied()
    }

    fn iter_strides(&self) -> Self::Iter<'_> {
        self.iter().copied()
    }
}

impl<S: Strides + ?Sized> Strides for &S {
    type Iter<'a>
        = S::Iter<'a>
    where
        Self: 'a;

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        (**self).axis_stride(axis)
    }

    fn iter_strides(&self) -> Self::Iter<'_> {
        (**self).iter_strides()
    }
}
