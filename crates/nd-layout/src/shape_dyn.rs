use alloc::vec::Vec;

use crate::{AxisValuesDyn, Shape, ShapeN};

pub type ShapeDyn = AxisValuesDyn<usize>;

impl ShapeDyn {
    #[must_use]
    pub fn from_shape<S: Shape + ?Sized>(shape: &S) -> Self {
        let mut values = Vec::with_capacity(shape.ndim());
        values.extend(shape.iter());
        Self::from(values)
    }

    #[must_use]
    pub fn try_into_fixed<const N: usize>(&self) -> Option<ShapeN<N>> {
        let values: [usize; N] = self.as_slice().try_into().ok()?;
        Some(ShapeN::new(values))
    }
}

impl Shape for AxisValuesDyn<usize> {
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
