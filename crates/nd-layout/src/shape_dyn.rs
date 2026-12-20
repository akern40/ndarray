use alloc::vec::Vec;

use crate::{
    AxisValuesDyn, CoBroadcast, CoBroadcastTarget, CoBroadcastTo, InsertShapeAxis, Ranked,
    RemoveShapeAxis, ReorderShape, ResizeAxis, Shape, ShapeN,
};

pub type ShapeDyn = AxisValuesDyn<usize>;

impl ShapeDyn {
    pub fn from_shape<S: Shape + ?Sized>(shape: &S) -> Self {
        let mut values = Vec::with_capacity(shape.ndim());
        values.extend(shape.iter_lens());
        Self::from(values)
    }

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

    fn iter_lens(&self) -> Self::Iter<'_> {
        self.as_slice().iter().copied()
    }
}

impl ResizeAxis for ShapeDyn {
    type Resized = Self;

    fn resize_axis(self, axis: usize, len: usize) -> Option<Self::Resized> {
        self.with_value(axis, len)
    }
}

impl ReorderShape for ShapeDyn {
    type Reordered = Self;

    fn reverse_axes(self) -> Self::Reordered {
        AxisValuesDyn::reverse_values(self)
    }

    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered> {
        AxisValuesDyn::swap_values(self, first, second)
    }

    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered> {
        AxisValuesDyn::permute_values(self, order)
    }
}

impl RemoveShapeAxis for ShapeDyn {
    type Removed = Self;

    fn remove_axis(self, axis: usize) -> Option<Self::Removed> {
        if axis >= self.ndim() {
            return None;
        }
        let mut values = Vec::from(self.into_boxed_slice());
        values.remove(axis);
        Some(Self::from(values))
    }
}

impl InsertShapeAxis for ShapeDyn {
    type Inserted = Self;

    fn insert_axis(self, axis: usize, len: usize) -> Option<Self::Inserted> {
        let src = self.as_slice();
        if axis > src.len() {
            return None;
        }
        let mut values = Vec::with_capacity(src.len() + 1);
        values.extend_from_slice(src.get(..axis)?);
        values.push(len);
        values.extend_from_slice(src.get(axis..)?);
        Some(Self::from(values))
    }
}

impl CoBroadcast<Self> for ShapeDyn {
    type Output = Self;

    #[inline]
    fn co_broadcast(&self, other: &Self) -> Option<Self::Output> {
        self.co_broadcast_to(other)
    }
}

impl<const N: usize> CoBroadcast<ShapeDyn> for ShapeN<N> {
    type Output = ShapeDyn;

    #[inline]
    fn co_broadcast(&self, other: &ShapeDyn) -> Option<Self::Output> {
        self.co_broadcast_to(other)
    }
}

impl<const M: usize> CoBroadcast<ShapeN<M>> for ShapeDyn {
    type Output = Self;

    #[inline]
    fn co_broadcast(&self, other: &ShapeN<M>) -> Option<Self::Output> {
        self.co_broadcast_to(other)
    }
}

impl CoBroadcastTarget for ShapeDyn {
    #[inline]
    fn try_from_fn<F>(ndim: usize, mut f: F) -> Option<Self>
    where
        F: FnMut(usize) -> Option<usize>,
    {
        let mut out = Vec::with_capacity(ndim);
        for axis in 0..ndim {
            out.push(f(axis)?);
        }
        Some(Self::from(out))
    }
}
