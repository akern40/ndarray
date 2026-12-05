use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use nd_layout::{AxisValuesDyn, DynRank, Order, Ranked, Shape};

use crate::strides::fill_contiguous_strides;
use crate::{Strides, StridesN};

#[repr(transparent)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StridesDyn(AxisValuesDyn<isize>);

impl StridesDyn {
    #[must_use]
    pub fn new(values: &[isize]) -> Self {
        Self(AxisValuesDyn::new(values))
    }

    #[must_use]
    pub fn as_slice(&self) -> &[isize] {
        self.0.as_slice()
    }

    #[must_use]
    pub fn into_boxed_slice(self) -> Box<[isize]> {
        self.0.into_boxed_slice()
    }

    pub(crate) fn with_value(self, axis: usize, value: isize) -> Option<Self> {
        self.0.with_value(axis, value).map(Self)
    }

    pub(crate) fn reverse_axes(self) -> Self {
        Self(self.0.reverse_values())
    }

    pub(crate) fn swap_axes(self, first: usize, second: usize) -> Option<Self> {
        self.0.swap_values(first, second).map(Self)
    }

    pub(crate) fn permute_axes(self, order: &[usize]) -> Option<Self> {
        self.0.permute_values(order).map(Self)
    }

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

impl From<&[isize]> for StridesDyn {
    fn from(values: &[isize]) -> Self {
        Self::new(values)
    }
}

impl<const N: usize> From<[isize; N]> for StridesDyn {
    fn from(values: [isize; N]) -> Self {
        Self::new(&values)
    }
}

impl From<Vec<isize>> for StridesDyn {
    fn from(values: Vec<isize>) -> Self {
        Self(AxisValuesDyn::from(values))
    }
}

impl From<Box<[isize]>> for StridesDyn {
    fn from(values: Box<[isize]>) -> Self {
        Self(AxisValuesDyn::from(values))
    }
}

impl<const N: usize> From<StridesN<N>> for StridesDyn {
    fn from(values: StridesN<N>) -> Self {
        Self::new(values.as_slice())
    }
}

impl<const N: usize> TryFrom<&StridesDyn> for StridesN<N> {
    type Error = ();

    fn try_from(values: &StridesDyn) -> Result<Self, Self::Error> {
        let array: [isize; N] = values.as_slice().try_into().map_err(|_| ())?;
        Ok(Self::new(array))
    }
}

impl AsRef<[isize]> for StridesDyn {
    fn as_ref(&self) -> &[isize] {
        self.as_slice()
    }
}

impl Ranked for StridesDyn {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.0.ndim()
    }
}

impl Strides for StridesDyn {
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
