use crate::{AxisValuesN, Ranked};

pub trait Shape: Ranked {
    type Iter<'a>: Iterator<Item = usize>
    where
        Self: 'a;

    #[must_use]
    fn axis_len(&self, axis: usize) -> Option<usize>;

    #[must_use]
    fn size(&self) -> Option<usize> {
        let mut product = Some(1_usize);
        for len in self.iter() {
            if len == 0 {
                return Some(0);
            }
            if let Some(value) = product {
                product = value.checked_mul(len);
            }
        }
        product
    }

    fn iter(&self) -> Self::Iter<'_>;
}

pub type ShapeN<const N: usize> = AxisValuesN<usize, N>;

impl<const N: usize> Shape for AxisValuesN<usize, N> {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, usize>>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize> {
        self.as_slice().get(axis).copied()
    }

    fn iter(&self) -> Self::Iter<'_> {
        self.as_slice().iter().copied()
    }
}
