use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::{DynRank, Ranked, Shape, ShapeN};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShapeDyn {
    lengths: Box<[usize]>,
}

impl ShapeDyn {
    #[must_use]
    pub fn new(lengths: &[usize]) -> Self {
        Self {
            lengths: lengths.into(),
        }
    }

    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.lengths
    }

    #[must_use]
    pub fn into_boxed_slice(self) -> Box<[usize]> {
        self.lengths
    }
}

impl From<&[usize]> for ShapeDyn {
    fn from(lengths: &[usize]) -> Self {
        Self::new(lengths)
    }
}

impl<const N: usize> From<[usize; N]> for ShapeDyn {
    fn from(lengths: [usize; N]) -> Self {
        Self::new(&lengths)
    }
}

impl<const N: usize> From<ShapeN<N>> for ShapeDyn {
    fn from(shape: ShapeN<N>) -> Self {
        Self::new(shape.as_slice())
    }
}

impl From<Box<[usize]>> for ShapeDyn {
    fn from(lengths: Box<[usize]>) -> Self {
        Self { lengths }
    }
}

impl From<Vec<usize>> for ShapeDyn {
    fn from(lengths: Vec<usize>) -> Self {
        Self {
            lengths: lengths.into_boxed_slice(),
        }
    }
}

impl AsRef<[usize]> for ShapeDyn {
    fn as_ref(&self) -> &[usize] {
        self.as_slice()
    }
}

impl Ranked for ShapeDyn {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.lengths.len()
    }
}

impl Shape for ShapeDyn {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, usize>>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize> {
        self.lengths.get(axis).copied()
    }

    fn iter(&self) -> Self::Iter<'_> {
        self.lengths.iter().copied()
    }
}
