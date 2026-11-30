use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::{DynRank, Ranked, Strides, StridesN};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StridesDyn {
    strides: Box<[isize]>,
}

impl StridesDyn {
    #[must_use]
    pub fn new(strides: &[isize]) -> Self {
        Self {
            strides: strides.into(),
        }
    }

    #[must_use]
    pub fn as_slice(&self) -> &[isize] {
        &self.strides
    }

    #[must_use]
    pub fn into_boxed_slice(self) -> Box<[isize]> {
        self.strides
    }
}

impl From<&[isize]> for StridesDyn {
    fn from(strides: &[isize]) -> Self {
        Self::new(strides)
    }
}

impl<const N: usize> From<[isize; N]> for StridesDyn {
    fn from(strides: [isize; N]) -> Self {
        Self::new(&strides)
    }
}

impl<const N: usize> From<StridesN<N>> for StridesDyn {
    fn from(strides: StridesN<N>) -> Self {
        Self::new(strides.as_slice())
    }
}

impl From<Box<[isize]>> for StridesDyn {
    fn from(strides: Box<[isize]>) -> Self {
        Self { strides }
    }
}

impl From<Vec<isize>> for StridesDyn {
    fn from(strides: Vec<isize>) -> Self {
        Self {
            strides: strides.into_boxed_slice(),
        }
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
        self.strides.len()
    }
}

impl Strides for StridesDyn {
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
