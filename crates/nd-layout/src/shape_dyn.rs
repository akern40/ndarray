use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::shape::broadcast_slices;
use crate::{
    AxisValuesDyn, BroadcastShape, DynRank, InsertShapeAxis, Ranked, RemoveShapeAxis, ReorderShape,
    ResizeAxis, Shape, ShapeN,
};

pub type ShapeDyn = AxisValuesDyn<usize>;

impl ShapeDyn {
    #[must_use]
    pub fn from_shape<S: Shape + ?Sized>(shape: &S) -> Self {
        let mut values = Vec::with_capacity(shape.ndim());
        values.extend(shape.iter_lens());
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

    fn iter_lens(&self) -> Self::Iter<'_> {
        self.as_slice().iter().copied()
    }
}

impl Ranked for Vec<usize> {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.len()
    }
}

impl Shape for Vec<usize> {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, usize>>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize> {
        self.get(axis).copied()
    }

    fn iter_lens(&self) -> Self::Iter<'_> {
        self.as_slice().iter().copied()
    }
}

impl Ranked for Box<[usize]> {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.len()
    }
}

impl Shape for Box<[usize]> {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, usize>>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize> {
        self.get(axis).copied()
    }

    fn iter_lens(&self) -> Self::Iter<'_> {
        self.iter().copied()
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
        AxisValuesDyn::reverse_axes(self)
    }

    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered> {
        AxisValuesDyn::swap_axes(self, first, second)
    }

    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered> {
        AxisValuesDyn::permute_axes(self, order)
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

impl BroadcastShape<Self> for ShapeDyn {
    type Broadcasted = Self;

    fn broadcast_with(&self, other: &Self) -> Option<Self::Broadcasted> {
        let out_ndim = self.ndim().max(other.ndim());
        let mut out = vec![0; out_ndim];
        broadcast_slices(self.as_slice(), other.as_slice(), &mut out)?;
        Some(Self::from(out))
    }
}

impl<const N: usize> BroadcastShape<ShapeDyn> for ShapeN<N> {
    type Broadcasted = ShapeDyn;

    fn broadcast_with(&self, other: &ShapeDyn) -> Option<Self::Broadcasted> {
        let out_ndim = N.max(other.ndim());
        let mut out = vec![0; out_ndim];
        broadcast_slices(self.as_array(), other.as_slice(), &mut out)?;
        Some(ShapeDyn::from(out))
    }
}

impl<const M: usize> BroadcastShape<ShapeN<M>> for ShapeDyn {
    type Broadcasted = Self;

    fn broadcast_with(&self, other: &ShapeN<M>) -> Option<Self::Broadcasted> {
        let out_ndim = self.ndim().max(M);
        let mut out = vec![0; out_ndim];
        broadcast_slices(self.as_slice(), other.as_array(), &mut out)?;
        Some(Self::from(out))
    }
}
