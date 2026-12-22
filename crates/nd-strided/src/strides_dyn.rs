use core::alloc::Allocator;

use alloc::boxed::Box;
use alloc::vec::Vec;

use nd_layout::{AxisValuesDyn, DynRank, Order, Ranked, Shape, ShapeDyn};

use crate::strides::fill_contiguous_strides;
use crate::{Strides, StridesN};

#[repr(transparent)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StridesDyn(AxisValuesDyn<isize>);

impl StridesDyn {
    pub fn new(values: &[isize]) -> Self {
        Self(AxisValuesDyn::new(values))
    }

    pub fn as_slice(&self) -> &[isize] {
        self.0.as_slice()
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [isize] {
        self.0.as_mut_slice()
    }

    pub(crate) fn try_insert(&mut self, axis: usize, value: isize) -> Option<()> {
        self.0.try_insert(axis, value)
    }

    pub(crate) fn try_remove(&mut self, axis: usize) -> Option<isize> {
        self.0.try_remove(axis)
    }

    pub(crate) fn with_value(mut self, axis: usize, value: isize) -> Option<Self> {
        *self.0.get_mut(axis)? = value;
        Some(self)
    }

    pub(crate) fn reverse_axes(mut self) -> Self {
        self.0.reverse_values();
        self
    }

    pub(crate) fn swap_axes(mut self, first: usize, second: usize) -> Option<Self> {
        self.0.swap_values(first, second)?;
        Some(self)
    }

    pub(crate) fn permute_axes(mut self, order: &[usize]) -> Option<Self> {
        self.0.permute_values(order)?;
        Some(self)
    }

    pub fn row_major<S: Shape + ?Sized>(shape: &S) -> Option<Self> {
        Self::contiguous(shape, Order::RowMajor)
    }

    pub fn col_major<S: Shape + ?Sized>(shape: &S) -> Option<Self> {
        Self::contiguous(shape, Order::ColMajor)
    }

    pub fn contiguous<S: Shape + ?Sized>(shape: &S, order: Order) -> Option<Self> {
        let lens = ShapeDyn::from_shape(shape);
        let mut strides = AxisValuesDyn::from_elem(0_isize, lens.ndim());
        fill_contiguous_strides(lens.as_slice(), strides.as_mut_slice(), order)?;
        Some(Self(strides))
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

impl<const INLINE: usize, A: Allocator> Strides for AxisValuesDyn<isize, INLINE, A> {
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
