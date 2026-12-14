#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;
use core::ops::ControlFlow;

use nd_layout::{IndexSpace, Order, Shape, ShapeN};
#[cfg(feature = "alloc")]
use nd_layout::{Ranked, ShapeDyn};

mod adapters;
mod collect;
mod indices;
mod plan;

pub use adapters::{Indexed, IndexedIntoIter, Map};
pub use collect::{CollectError, FromNdIter, NdSink, NdSinkUninit, shapes_equal};
pub use indices::{IndicesOrd, IndicesUnord};
pub use plan::IndexedPlan;

/// Shape index conversion helpers so `NdIter` can borrow `&Sh::Index` in
/// `try_fold_indexed` (zero allocation even for `ShapeDyn`) and still produce
/// owned indices in `.indexed()` or flat offsets in `.collect_flat()`.
pub trait IndexOwned: IndexSpace<Shape = Self> + Shape {
    type OwnedIndex;

    #[must_use]
    fn zero_index(&self) -> Self::OwnedIndex;

    #[must_use]
    fn index_as_mut_slice(owned: &mut Self::OwnedIndex) -> &mut [usize];

    #[must_use]
    fn index_ref(owned: &Self::OwnedIndex) -> &Self::Index;

    #[must_use]
    fn own_index(index: &Self::Index) -> Self::OwnedIndex;

    #[must_use]
    fn index_as_slice(index: &Self::Index) -> &[usize];
}

impl<const N: usize> IndexOwned for ShapeN<N> {
    type OwnedIndex = [usize; N];

    #[inline]
    fn zero_index(&self) -> Self::OwnedIndex {
        [0; N]
    }

    #[inline]
    fn index_as_mut_slice(owned: &mut Self::OwnedIndex) -> &mut [usize] {
        owned.as_mut_slice()
    }

    #[inline]
    fn index_ref(owned: &Self::OwnedIndex) -> &Self::Index {
        owned
    }

    #[inline]
    fn own_index(index: &Self::Index) -> Self::OwnedIndex {
        *index
    }

    #[inline]
    fn index_as_slice(index: &Self::Index) -> &[usize] {
        index.as_slice()
    }
}

#[cfg(feature = "alloc")]
impl IndexOwned for ShapeDyn {
    type OwnedIndex = Vec<usize>;

    #[inline]
    fn zero_index(&self) -> Self::OwnedIndex {
        alloc::vec![0; self.ndim()]
    }

    #[inline]
    fn index_as_mut_slice(owned: &mut Self::OwnedIndex) -> &mut [usize] {
        owned.as_mut_slice()
    }

    #[inline]
    fn index_ref(owned: &Self::OwnedIndex) -> &Self::Index {
        owned.as_slice()
    }

    #[inline]
    fn own_index(index: &Self::Index) -> Self::OwnedIndex {
        index.to_vec()
    }

    #[inline]
    fn index_as_slice(index: &Self::Index) -> &[usize] {
        index
    }
}

/// Entry point into N-dimensional iteration.
///
/// Traversal order is chosen once here — either explicitly ordered via
/// [`into_iter_ord`](Self::into_iter_ord) or explicitly unordered via
/// [`into_iter_unord`](Self::into_iter_unord). All downstream [`NdIter`]
/// combinators and consumers inherit that choice with no extra `Order` arguments.
pub trait IntoNdIter: Sized {
    type Item;
    type Shape: IndexOwned;
    type Ord: OrderedNdIter
        + NdIter<Item = Self::Item, Shape = Self::Shape>
        + IntoIterator<Item = Self::Item>;
    type Unord: NdIter<Item = Self::Item, Shape = Self::Shape>;

    #[must_use]
    fn into_iter_ord(self, order: Order) -> Self::Ord;

    #[must_use]
    fn into_iter_unord(self) -> Self::Unord;
}

/// Core N-dimensional traversal trait (the N-D analog of `core::iter::Iterator`).
///
/// Preserves [`Shape`](Self::Shape) across combinators such as [`map`](Self::map)
/// and [`indexed`](Self::indexed), and uses internal iteration (`try_fold` /
/// `try_fold_indexed`) as its primary fast path.
pub trait NdIter: Sized {
    type Item;
    type Shape: IndexOwned;

    #[must_use]
    fn shape(&self) -> &Self::Shape;

    fn try_fold_indexed<B, F>(self, init: B, f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>;

    #[inline]
    fn try_fold<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, Self::Item) -> ControlFlow<B, B>,
    {
        self.try_fold_indexed(init, |acc, _index, item| f(acc, item))
    }

    #[inline]
    #[must_use]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        match self.try_fold(init, |acc, item| ControlFlow::Continue(f(acc, item))) {
            ControlFlow::Continue(acc) | ControlFlow::Break(acc) => acc,
        }
    }

    #[inline]
    #[must_use]
    fn fold_indexed<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        match self.try_fold_indexed(init, |acc, idx, item| {
            ControlFlow::Continue(f(acc, idx, item))
        }) {
            ControlFlow::Continue(acc) | ControlFlow::Break(acc) => acc,
        }
    }

    #[inline]
    fn for_each<F>(self, mut f: F)
    where
        F: FnMut(Self::Item),
    {
        let () = self.fold((), |(), item| f(item));
    }

    #[inline]
    fn for_each_indexed<F>(self, mut f: F)
    where
        F: FnMut(&<Self::Shape as IndexSpace>::Index, Self::Item),
    {
        let () = self.fold_indexed((), |(), idx, item| f(idx, item));
    }

    #[inline]
    #[must_use]
    fn map<U, F>(self, f: F) -> Map<Self, F>
    where
        F: FnMut(Self::Item) -> U,
    {
        Map::new(self, f)
    }

    #[inline]
    #[must_use]
    fn indexed(self) -> Indexed<Self> {
        Indexed::new(self)
    }

    #[inline]
    #[must_use]
    fn collect<Out>(self) -> Out
    where
        Out: FromNdIter<Self::Item, Self::Shape>,
    {
        Out::from_nd_iter(self)
    }

    /// Writes every item into `dst` at its logical index.
    ///
    /// # Errors
    ///
    /// Returns [`CollectError::ShapeMismatch`] if `dst` has a different shape.
    #[inline]
    fn try_collect_into<Dst>(self, dst: &mut Dst) -> Result<(), CollectError>
    where
        Dst: NdSink<Self::Item, Self::Shape> + ?Sized,
    {
        dst.try_collect_from(self)
    }

    /// Initializes every slot of `dst` at its logical index.
    ///
    /// # Errors
    ///
    /// Returns [`CollectError::ShapeMismatch`] if `dst` has a different shape.
    #[inline]
    fn try_collect_into_uninit<Dst>(self, dst: Dst) -> Result<Dst::Initialized, CollectError>
    where
        Self: TrustedNdIter,
        Dst: NdSinkUninit<Self::Item, Self::Shape>,
    {
        dst.try_collect_from_uninit(self)
    }

    #[cfg(feature = "alloc")]
    #[must_use]
    fn collect_flat(self, order: Order) -> Vec<Self::Item>
    where
        Self: TrustedNdIter,
    {
        collect::collect_flat_vec(self, order)
    }
}

/// An [`NdIter`] with an explicit deterministic traversal [`Order`], which can
/// also be linearized into a 1-D `core::iter::Iterator` via [`IntoIterator`].
pub trait OrderedNdIter: NdIter + IntoIterator<Item = <Self as NdIter>::Item> {
    #[must_use]
    fn order(&self) -> Order;
}

/// Marker trait guaranteeing that `try_fold_indexed` visits every logical index
/// in `0..self.shape()` exactly once (a bijection over the index space).
///
/// # Safety
///
/// Implementors must ensure that `try_fold_indexed`, when run to completion
/// without early `ControlFlow::Break`, yields every valid logical index of
/// `self.shape()` exactly once, with no duplicates, omissions, or out-of-bounds
/// coordinates. Consumers such as [`NdSinkUninit`] rely on this to scatter-write
/// into `MaybeUninit` buffers without leaving uninitialized slots or leaking
/// overwritten values.
pub unsafe trait TrustedNdIter: NdIter {}

/// An [`NdIter`] that can be split along an axis into two disjoint sub-iterators.
///
/// Serves as the hook-in point for deterministic parallel execution (`nd-rayon`)
/// and generic axis chunking.
pub trait SplitNdIter: NdIter {
    #[must_use]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)>;
}

pub(crate) fn debug_shape_field<Sh: Shape + fmt::Debug>(
    f: &mut fmt::Formatter<'_>,
    name: &str,
    shape: &Sh,
) -> fmt::Result {
    f.debug_struct(name)
        .field("shape", shape)
        .finish_non_exhaustive()
}
