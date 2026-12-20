#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::ShapeDyn;
use crate::{Layout, Rank, Shape, ShapeN};

/// Trait for broadcasting a shape with another.
pub trait CoBroadcast<Rhs: Shape>: Shape {
    /// The type of the target shape.
    type Output: Shape;

    /// Create an appropriate broadcast target shape for both `self` and `other`.
    ///
    /// Returns `None` if the two shapes do not have a common broadcast target.
    ///
    /// # See also
    ///
    /// * [`Broadcast`] for broadcasting a layout to a target shape.
    /// * [`CoBroadcastTo`] for an output-generic version that works across both fixed-rank and dynamic-rank shapes.
    fn co_broadcast(&self, other: &Rhs) -> Option<Self::Output>;
}

pub trait CoBroadcastTo<Rhs: Shape>: Shape {
    fn co_broadcast_to<T: TryFromAxisLens>(&self, other: &Rhs) -> Option<T>;
}

pub trait TryFromAxisLens: Shape + Sized {
    fn try_from_fn<F: FnMut(usize) -> Option<usize>>(ndim: usize, f: F) -> Option<Self>;
}

pub unsafe trait Broadcast<S: Shape>: Layout {
    type Broadcasted: Layout<Shape = S>;

    fn broadcast_to(self, target: S) -> Option<Self::Broadcasted>;
}

impl<Lhs: Shape, Rhs: Shape> CoBroadcastTo<Rhs> for Lhs {
    #[inline]
    fn co_broadcast_to<T: TryFromAxisLens>(&self, other: &Rhs) -> Option<T> {
        let lhs_rank = self.ndim();
        let rhs_rank = other.ndim();
        let rank = T::NDim::N.unwrap_or(lhs_rank.max(rhs_rank));
        let lhs_pad = rank.checked_sub(lhs_rank)?;
        let rhs_pad = rank.checked_sub(rhs_rank)?;
        T::try_from_fn(rank, |axis| {
            let a = match axis.checked_sub(lhs_pad) {
                Some(axis) => self.axis_len(axis)?,
                None => 1,
            };
            let b = match axis.checked_sub(rhs_pad) {
                Some(axis) => other.axis_len(axis)?,
                None => 1,
            };
            broadcast_axis_len(a, b)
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

impl<const N: usize> CoBroadcast<Self> for ShapeN<N> {
    type Output = Self;

    #[inline]
    fn co_broadcast(&self, other: &Self) -> Option<Self::Output> {
        self.co_broadcast_to(other)
    }
}

impl<const N: usize> TryFromAxisLens for ShapeN<N> {
    #[inline]
    fn try_from_fn<F: FnMut(usize) -> Option<usize>>(ndim: usize, mut f: F) -> Option<Self> {
        if ndim != N {
            return None;
        }
        let mut out = [0; N];
        for (axis, dst) in out.iter_mut().enumerate() {
            *dst = f(axis)?;
        }
        Some(Self::new(out))
    }
}

#[cfg(feature = "alloc")]
impl CoBroadcast<Self> for ShapeDyn {
    type Output = Self;

    #[inline]
    fn co_broadcast(&self, other: &Self) -> Option<Self::Output> {
        self.co_broadcast_to(other)
    }
}

#[cfg(feature = "alloc")]
impl<const N: usize> CoBroadcast<ShapeDyn> for ShapeN<N> {
    type Output = ShapeDyn;

    #[inline]
    fn co_broadcast(&self, other: &ShapeDyn) -> Option<Self::Output> {
        self.co_broadcast_to(other)
    }
}

#[cfg(feature = "alloc")]
impl<const M: usize> CoBroadcast<ShapeN<M>> for ShapeDyn {
    type Output = Self;

    #[inline]
    fn co_broadcast(&self, other: &ShapeN<M>) -> Option<Self::Output> {
        self.co_broadcast_to(other)
    }
}

#[cfg(feature = "alloc")]
impl TryFromAxisLens for ShapeDyn {
    #[inline]
    fn try_from_fn<F: FnMut(usize) -> Option<usize>>(ndim: usize, mut f: F) -> Option<Self> {
        let mut out = Vec::with_capacity(ndim);
        for axis in 0..ndim {
            out.push(f(axis)?);
        }
        Some(Self::from(out))
    }
}
