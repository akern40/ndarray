//! Type-level rank evidence and its connection to runtime axis counts.

use core::fmt::Debug;

/// Type-level evidence about a value's rank.
///
/// # Example
/// ```
/// use nd_layout::{ConstRank, Rank};
///
/// assert_eq!(ConstRank::<2>::N, Some(2));
/// ```
///
/// # See also
///
/// * [`ConstRank`]: A compile-time known rank.
/// * [`DynRank`]: A rank not known at compile time.
/// * [`Ranked`]: A trait for types that have a rank.
pub trait Rank: Copy + Eq + Debug + Send + Sync {
    /// The compile-time rank, or `None` if the rank is not known at compile time.
    const N: Option<usize>;
}

/// A compile-time known rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstRank<const N: usize>;

impl<const N: usize> Rank for ConstRank<N> {
    const N: Option<usize> = Some(N);
}

/// Representation of a rank not known at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynRank;

impl Rank for DynRank {
    const N: Option<usize> = None;
}

/// Connects a value's runtime rank with compile-time rank evidence.
///
/// If `Self::NDim::N` is `Some(n)`, `ndim()` must return `n`. If it is `None`,
/// the rank is not known at compile time and `ndim()` is the only source of rank information.
///
/// # Example
/// ```
/// use nd_layout::{Rank, Ranked, ShapeN};
///
/// fn static_rank<T: Ranked + ?Sized>(_: &T) -> Option<usize> {
///     T::NDim::N
/// }
///
/// let shape = ShapeN::new([3, 4]);
///
/// assert_eq!(shape.ndim(), 2);
/// assert_eq!(static_rank(&shape), Some(2));
/// ```
///
/// # See also
///
/// * [`Rank`]: Type-level rank evidence.
/// * [`ConstRank`]: A compile-time known rank.
/// * [`DynRank`]: A rank not known at compile time.
pub trait Ranked {
    /// The type-level rank evidence for this value.
    type NDim: Rank;

    /// The runtime number of axes.
    fn ndim(&self) -> usize;
}

impl<T: Ranked + ?Sized> Ranked for &T {
    type NDim = T::NDim;

    fn ndim(&self) -> usize {
        (**self).ndim()
    }
}
