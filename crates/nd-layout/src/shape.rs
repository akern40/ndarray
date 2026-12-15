#[cfg(feature = "alloc")]
use crate::ShapeDyn;
use crate::{AxisValuesN, Order, Ranked};

pub trait Shape: Ranked {
    type Iter<'a>: Iterator<Item = usize>
    where
        Self: 'a;

    #[must_use]
    fn axis_len(&self, axis: usize) -> Option<usize>;

    #[must_use]
    fn size(&self) -> Option<usize> {
        let mut product = Some(1_usize);
        for len in self.iter_lens() {
            if len == 0 {
                return Some(0);
            }
            if let Some(value) = product {
                product = value.checked_mul(len);
            }
        }
        product
    }

    fn iter_lens(&self) -> Self::Iter<'_>;

    #[inline]
    #[must_use]
    fn eq_shape<S: Shape + ?Sized>(&self, other: &S) -> bool {
        self.ndim() == other.ndim() && self.iter_lens().eq(other.iter_lens())
    }

    #[inline]
    #[must_use]
    fn flat_offset(&self, index: &[usize], order: Order) -> Option<usize> {
        let rank = self.ndim();
        if index.len() != rank {
            return None;
        }
        let mut flat = 0_usize;
        match order {
            Order::RowMajor => {
                for (&coord, len) in index.iter().zip(self.iter_lens()) {
                    if coord >= len {
                        return None;
                    }
                    flat = flat.checked_mul(len)?.checked_add(coord)?;
                }
            }
            Order::ColMajor => {
                for axis in (0..rank).rev() {
                    let len = self.axis_len(axis)?;
                    let coord = *index.get(axis)?;
                    if coord >= len {
                        return None;
                    }
                    flat = flat.checked_mul(len)?.checked_add(coord)?;
                }
            }
        }
        Some(flat)
    }
}

pub trait ResizeAxis: Shape {
    type Resized: Shape<NDim = Self::NDim>;

    #[must_use]
    fn resize_axis(self, axis: usize, len: usize) -> Option<Self::Resized>;
}

pub trait ReorderShape: Shape {
    type Reordered: Shape<NDim = Self::NDim>;

    #[must_use]
    fn reverse_axes(self) -> Self::Reordered;

    #[must_use]
    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered>;

    #[must_use]
    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered>;
}

pub trait RemoveShapeAxis: Shape {
    type Removed: Shape;

    #[must_use]
    fn remove_axis(self, axis: usize) -> Option<Self::Removed>;
}

pub trait InsertShapeAxis: Shape {
    type Inserted: Shape;

    #[must_use]
    fn insert_axis(self, axis: usize, len: usize) -> Option<Self::Inserted>;
}

pub trait BroadcastShape<Rhs: Shape>: Shape {
    type Broadcasted: Shape;

    #[must_use]
    fn broadcast_with(&self, other: &Rhs) -> Option<Self::Broadcasted>;
}

pub(crate) const fn broadcast_axis_len(a: usize, b: usize) -> Option<usize> {
    if a == b {
        Some(a)
    } else if a == 1 {
        Some(b)
    } else if b == 1 {
        Some(a)
    } else {
        None
    }
}

#[cfg(feature = "alloc")]
pub(crate) fn broadcast_slices(lhs: &[usize], rhs: &[usize], out: &mut [usize]) -> Option<()> {
    let (long, short) = if lhs.len() >= rhs.len() {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let pad = long.len() - short.len();
    out.get_mut(..pad)?.copy_from_slice(long.get(..pad)?);
    for ((&a, &b), dst) in long
        .get(pad..)?
        .iter()
        .zip(short.iter())
        .zip(out.get_mut(pad..)?.iter_mut())
    {
        *dst = broadcast_axis_len(a, b)?;
    }
    Some(())
}

pub type ShapeN<const N: usize> = AxisValuesN<usize, N>;

impl<const N: usize> ShapeN<N> {
    #[must_use]
    pub fn try_from_shape<S: Shape + ?Sized>(shape: &S) -> Option<Self> {
        if shape.ndim() != N {
            return None;
        }
        let mut values = [0; N];
        let mut iter = shape.iter_lens();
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

    fn remove_axis_into<const M: usize>(self, axis: usize) -> Option<ShapeN<M>> {
        if axis >= N {
            return None;
        }
        let mut values = [0; M];
        let src = self.as_array();
        values.get_mut(..axis)?.copy_from_slice(src.get(..axis)?);
        values
            .get_mut(axis..)?
            .copy_from_slice(src.get(axis + 1..)?);
        Some(ShapeN::new(values))
    }

    fn insert_axis_into<const M: usize>(self, axis: usize, len: usize) -> Option<ShapeN<M>> {
        if axis > N {
            return None;
        }
        let mut values = [len; M];
        for (src_idx, &src_len) in self.as_array().iter().enumerate() {
            let dst_idx = if src_idx < axis { src_idx } else { src_idx + 1 };
            *values.get_mut(dst_idx)? = src_len;
        }
        Some(ShapeN::new(values))
    }
}

impl<const N: usize> ResizeAxis for ShapeN<N> {
    type Resized = Self;

    fn resize_axis(self, axis: usize, len: usize) -> Option<Self::Resized> {
        self.with_value(axis, len)
    }
}

impl<const N: usize> ReorderShape for ShapeN<N> {
    type Reordered = Self;

    fn reverse_axes(self) -> Self::Reordered {
        AxisValuesN::reverse_values(self)
    }

    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered> {
        AxisValuesN::swap_values(self, first, second)
    }

    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered> {
        AxisValuesN::permute_values(self, order)
    }
}

impl<const N: usize> BroadcastShape<Self> for ShapeN<N> {
    type Broadcasted = Self;

    fn broadcast_with(&self, other: &Self) -> Option<Self::Broadcasted> {
        let mut out = [0; N];
        for ((&a, &b), dst) in self
            .as_array()
            .iter()
            .zip(other.as_array().iter())
            .zip(out.iter_mut())
        {
            *dst = broadcast_axis_len(a, b)?;
        }
        Some(Self::new(out))
    }
}

macro_rules! impl_shape_rank_step {
    ($(($higher:literal, $lower:literal)),* $(,)?) => {
        $(
            impl RemoveShapeAxis for ShapeN<$higher> {
                type Removed = ShapeN<$lower>;

                fn remove_axis(self, axis: usize) -> Option<Self::Removed> {
                    self.remove_axis_into(axis)
                }
            }

            impl InsertShapeAxis for ShapeN<$lower> {
                type Inserted = ShapeN<$higher>;

                fn insert_axis(self, axis: usize, len: usize) -> Option<Self::Inserted> {
                    self.insert_axis_into(axis, len)
                }
            }
        )*
    };
}

impl_shape_rank_step!(
    (1, 0),
    (2, 1),
    (3, 2),
    (4, 3),
    (5, 4),
    (6, 5),
    (7, 6),
    (8, 7),
    (9, 8),
    (10, 9),
    (11, 10),
    (12, 11),
);

impl<const N: usize> Shape for AxisValuesN<usize, N> {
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

impl<S: Shape + ?Sized> Shape for &S {
    type Iter<'a>
        = S::Iter<'a>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize> {
        (**self).axis_len(axis)
    }

    fn size(&self) -> Option<usize> {
        (**self).size()
    }

    fn iter_lens(&self) -> Self::Iter<'_> {
        (**self).iter_lens()
    }
}
