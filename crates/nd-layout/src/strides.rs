use crate::{AxisValuesN, ConstRank, DynRank, Order, Ranked, Shape};

pub trait Strides: Ranked {
    type Iter<'a>: Iterator<Item = isize>
    where
        Self: 'a;

    #[must_use]
    fn axis_stride(&self, axis: usize) -> Option<isize>;

    fn iter_strides(&self) -> Self::Iter<'_>;
}

pub type StridesN<const N: usize> = AxisValuesN<isize, N>;

pub(crate) fn fill_contiguous_strides(
    shape: &[usize],
    strides: &mut [isize],
    order: Order,
) -> Option<()> {
    let mut stride = 1_isize;
    match order {
        Order::RowMajor => {
            let mut iter = shape.iter().rev().zip(strides.iter_mut().rev()).peekable();
            while let Some((&len, dst)) = iter.next() {
                *dst = stride;
                if iter.peek().is_some() {
                    let len = isize::try_from(len).ok()?;
                    stride = stride.checked_mul(len)?;
                }
            }
        }
        Order::ColMajor => {
            let mut iter = shape.iter().zip(strides.iter_mut()).peekable();
            while let Some((&len, dst)) = iter.next() {
                *dst = stride;
                if iter.peek().is_some() {
                    let len = isize::try_from(len).ok()?;
                    stride = stride.checked_mul(len)?;
                }
            }
        }
    }
    Some(())
}

impl<const N: usize> StridesN<N> {
    #[must_use]
    pub fn row_major<S: Shape<NDim = ConstRank<N>> + ?Sized>(shape: &S) -> Option<Self> {
        Self::contiguous(shape, Order::RowMajor)
    }

    #[must_use]
    pub fn col_major<S: Shape<NDim = ConstRank<N>> + ?Sized>(shape: &S) -> Option<Self> {
        Self::contiguous(shape, Order::ColMajor)
    }

    #[must_use]
    pub fn contiguous<S: Shape<NDim = ConstRank<N>> + ?Sized>(
        shape: &S,
        order: Order,
    ) -> Option<Self> {
        let mut lens = [0_usize; N];
        let mut iter = shape.iter_lens();
        for slot in &mut lens {
            *slot = iter.next()?;
        }
        if iter.next().is_some() {
            return None;
        }
        let mut strides = [0_isize; N];
        fill_contiguous_strides(&lens, &mut strides, order)?;
        Some(Self::new(strides))
    }
}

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
