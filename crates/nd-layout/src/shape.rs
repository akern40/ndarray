#[cfg(feature = "alloc")]
use crate::ShapeDyn;
use crate::{AxisValuesN, Ranked};

pub trait Shape: Ranked + Eq {
    type Iter<'a>: Iterator<Item = usize>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize>;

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
}

pub trait ResizeAxis: Shape {
    type Resized: Shape<NDim = Self::NDim>;

    fn resize_axis(self, axis: usize, len: usize) -> Option<Self::Resized>;
}

pub trait ReorderShape: Shape {
    type Reordered: Shape<NDim = Self::NDim>;

    fn reverse_axes(self) -> Self::Reordered;

    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered>;

    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered>;
}

pub trait RemoveShapeAxis: Shape {
    type Removed: Shape;

    fn remove_axis(self, axis: usize) -> Option<Self::Removed>;
}

pub trait InsertShapeAxis: Shape {
    type Inserted: Shape;

    fn insert_axis(self, axis: usize, len: usize) -> Option<Self::Inserted>;
}

pub trait CoBroadcast<Rhs: Shape>: Shape {
    type Output: Shape;

    fn co_broadcast(&self, other: &Rhs) -> Option<Self::Output>;
}

pub trait CoBroadcastTo<Rhs: Shape>: Shape {
    fn co_broadcast_to<T: CoBroadcastTarget>(&self, other: &Rhs) -> Option<T>;
}

pub trait CoBroadcastTarget: Shape {
    fn try_from_axis_lens<F>(min_rank: usize, fill: F) -> Option<Self>
    where
        F: FnOnce(&mut [usize]) -> Option<()>,
        Self: Sized;
}

impl<Lhs: Shape, Rhs: Shape> CoBroadcastTo<Rhs> for Lhs {
    #[inline]
    fn co_broadcast_to<T: CoBroadcastTarget>(&self, other: &Rhs) -> Option<T> {
        let lhs_rank = self.ndim();
        let rhs_rank = other.ndim();
        T::try_from_axis_lens(lhs_rank.max(rhs_rank), |out| {
            let lhs_pad = out.len().checked_sub(lhs_rank)?;
            let rhs_pad = out.len().checked_sub(rhs_rank)?;
            for (axis, dst) in out.iter_mut().enumerate() {
                let a = match axis.checked_sub(lhs_pad) {
                    Some(axis) => self.axis_len(axis)?,
                    None => 1,
                };
                let b = match axis.checked_sub(rhs_pad) {
                    Some(axis) => other.axis_len(axis)?,
                    None => 1,
                };
                *dst = broadcast_axis_len(a, b)?;
            }
            Some(())
        })
    }
}

const fn broadcast_axis_len(a: usize, b: usize) -> Option<usize> {
    if a == 1 {
        Some(b)
    } else if b == 1 || a == b {
        Some(a)
    } else {
        None
    }
}

pub type ShapeN<const N: usize> = AxisValuesN<usize, N>;

impl<const N: usize> ShapeN<N> {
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

impl<const N: usize> CoBroadcast<Self> for ShapeN<N> {
    type Output = Self;

    #[inline]
    fn co_broadcast(&self, other: &Self) -> Option<Self::Output> {
        self.co_broadcast_to(other)
    }
}

impl<const N: usize> CoBroadcastTarget for ShapeN<N> {
    #[inline]
    fn try_from_axis_lens<F>(min_rank: usize, fill: F) -> Option<Self>
    where
        F: FnOnce(&mut [usize]) -> Option<()>,
    {
        if N < min_rank {
            return None;
        }
        let mut out = [1; N];
        fill(&mut out)?;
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
