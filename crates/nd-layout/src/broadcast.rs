#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::ShapeDyn;
use crate::{Layout, Rank, Shape, ShapeN, TryFromAxisLens};

/// Trait for computing a common broadcast target shape for two shapes.
///
/// # See also
///
/// * [`Broadcast`] for broadcasting a layout to a target shape.
/// * [`CoBroadcastTo`] for an output-generic version that works across
///     both fixed-rank and dynamic-rank shapes.
pub trait CoBroadcast<Rhs: Shape>: Shape {
    /// The type of the target shape.
    type Output: Shape;

    /// Create the mutual broadcast target shape for `self` and `other`.
    ///
    /// Returns `None` if the two shapes do not have a common broadcast target.
    ///
    /// # Examples
    ///
    /// ```
    /// # use nd_layout::{CoBroadcast, ShapeN};
    /// let row = ShapeN::new([1, 4]);
    /// let column = ShapeN::new([3, 1]);
    ///
    /// assert_eq!(row.co_broadcast(&column), Some(ShapeN::new([3, 4])));
    /// assert_eq!(column.co_broadcast(&row), Some(ShapeN::new([3, 4])));
    ///
    /// assert_eq!(row.co_broadcast(&ShapeN::new([5, 2])), None);
    /// ```
    fn co_broadcast(&self, other: &Rhs) -> Option<Self::Output>;
}

/// Computes a mutual broadcast shape using a caller-selected shape representation.
///
/// This is the shape-generic counterpart to [`CoBroadcast`].
/// Since `CoBroadcastTo` is driven by a caller-selected shape type,
/// it can represent broadcasts that would not otherwise be representable,
/// such as broadcasting rank-2 and rank-3 shapes together.
///
/// # See also
///
/// * [`Broadcast`] for broadcasting a layout to a target shape.
/// * [`CoBroadcast`] for a more restricted version without generic output.
pub trait CoBroadcastTo<Rhs: Shape>: Shape {
    /// Computes the mutual broadcast shape for `self` and `other` as `T`.
    ///
    /// If `T` has fixed rank, that rank is used as the broadcast rank;
    /// otherwise, the maximum of the ranks of `self` and `other` is used.
    /// Inputs with lower rank are padded with leading-one axes.
    ///
    /// Returns `None` if the input shapes are incompatible or if `T` cannot
    /// represent the required rank.
    ///
    /// # Examples
    ///
    /// ```
    /// # use nd_layout::{CoBroadcastTo, ShapeN};
    /// let matrix = ShapeN::new([2, 3]);
    /// let vector = ShapeN::new([3]);
    ///
    /// assert_eq!(
    ///     matrix.co_broadcast_to::<ShapeN<2>>(&vector),
    ///     Some(ShapeN::new([2, 3]))
    /// );
    ///
    /// assert_eq!(
    ///     matrix.co_broadcast_to::<ShapeN<3>>(&vector),
    ///     Some(ShapeN::new([1, 2, 3]))
    /// );
    ///
    /// assert_eq!(matrix.co_broadcast_to::<ShapeN<1>>(&vector), None);
    /// assert_eq!(
    ///     ShapeN::new([2]).co_broadcast_to::<ShapeN<1>>(&ShapeN::new([3])),
    ///     None
    /// );
    /// ```
    fn co_broadcast_to<T: TryFromAxisLens>(&self, other: &Rhs) -> Option<T>;
}

/// Changes a layout to an explicit broadcast target shape.
///
/// This is the layout-level counterpart to [`CoBroadcast`]; use that trait
/// (or [`CoBroadcastTo`]) to compute a target shape, then use this trait
/// to actually change a layout to that shape.
///
/// # Safety
///
/// This trait is unsafe to let broadcasted layouts be used without
/// re-verifying that they are safe for the same storage/cursor combination
pub unsafe trait Broadcast<S: Shape>: Layout {
    /// The type of the broadcasted layout.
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
