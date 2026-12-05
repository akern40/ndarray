use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::{AxisValuesDyn, DynRank, Ranked, Strides};

pub type StridesDyn = AxisValuesDyn<isize>;

impl Strides for AxisValuesDyn<isize> {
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

impl Ranked for Vec<isize> {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.len()
    }
}

impl Strides for Vec<isize> {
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

impl Ranked for Box<[isize]> {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.len()
    }
}

impl Strides for Box<[isize]> {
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
