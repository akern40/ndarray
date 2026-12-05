#[cfg(feature = "alloc")]
use crate::ShapeDyn;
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

impl<const N: usize> ShapeN<N> {
    #[must_use]
    pub fn try_from_shape<S: Shape + ?Sized>(shape: &S) -> Option<Self> {
        if shape.ndim() != N {
            return None;
        }
        let mut values = [0; N];
        let mut iter = shape.iter();
        for slot in &mut values {
            *slot = iter.next()?;
        }
        if iter.next().is_some() {
            return None;
        }
        Some(Self::new(values))
    }

    #[cfg(feature = "alloc")]
    #[must_use]
    pub fn into_dyn(self) -> ShapeDyn {
        ShapeDyn::new(self.as_array())
    }
}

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
