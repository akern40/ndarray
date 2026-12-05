use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::strides::fill_contiguous_strides;
use crate::{AxisValuesDyn, DynRank, Order, Ranked, Shape, Strides};

pub type StridesDyn = AxisValuesDyn<isize>;

impl StridesDyn {
    #[must_use]
    pub fn row_major<S: Shape + ?Sized>(shape: &S) -> Option<Self> {
        Self::contiguous(shape, Order::RowMajor)
    }

    #[must_use]
    pub fn col_major<S: Shape + ?Sized>(shape: &S) -> Option<Self> {
        Self::contiguous(shape, Order::ColMajor)
    }

    #[must_use]
    pub fn contiguous<S: Shape + ?Sized>(shape: &S, order: Order) -> Option<Self> {
        let mut lens = Vec::with_capacity(shape.ndim());
        lens.extend(shape.iter_lens());
        let mut strides = vec![0_isize; lens.len()];
        fill_contiguous_strides(&lens, &mut strides, order)?;
        Some(Self::from(strides))
    }
}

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
