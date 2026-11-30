use crate::{ConstRank, Ranked};

pub trait Strides: Ranked {
    type Iter<'a>: Iterator<Item = isize>
    where
        Self: 'a;

    #[must_use]
    fn axis_stride(&self, axis: usize) -> Option<isize>;

    fn iter(&self) -> Self::Iter<'_>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StridesN<const N: usize> {
    strides: [isize; N],
}

impl<const N: usize> StridesN<N> {
    #[must_use]
    pub const fn new(strides: [isize; N]) -> Self {
        Self { strides }
    }

    #[must_use]
    pub const fn as_array(&self) -> &[isize; N] {
        &self.strides
    }

    #[must_use]
    pub fn as_slice(&self) -> &[isize] {
        &self.strides
    }

    #[must_use]
    pub const fn into_array(self) -> [isize; N] {
        self.strides
    }
}

impl<const N: usize> From<[isize; N]> for StridesN<N> {
    fn from(strides: [isize; N]) -> Self {
        Self::new(strides)
    }
}

impl<const N: usize> From<StridesN<N>> for [isize; N] {
    fn from(strides: StridesN<N>) -> Self {
        strides.into_array()
    }
}

impl<const N: usize> AsRef<[isize]> for StridesN<N> {
    fn as_ref(&self) -> &[isize] {
        self.as_slice()
    }
}

impl<const N: usize> Ranked for StridesN<N> {
    type NDim = ConstRank<N>;

    fn ndim(&self) -> usize {
        N
    }
}

impl<const N: usize> Strides for StridesN<N> {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, isize>>
    where
        Self: 'a;

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.strides.get(axis).copied()
    }

    fn iter(&self) -> Self::Iter<'_> {
        self.strides.iter().copied()
    }
}
