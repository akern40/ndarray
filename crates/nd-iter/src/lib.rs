#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

use core::mem::MaybeUninit;
use core::ops::ControlFlow;

use nd_layout::{DensePlacement, IndexOwned, IndexSpace, Layout, Order, Ranked};

mod adapters;
mod collect;
mod indices;
mod plan;

pub use adapters::{Indexed, IndexedIntoIter, Map};
pub use collect::{CollectError, FromNdIter, NdSink, NdSinkUninit};
pub use indices::{IndicesOrd, IndicesUnord};
pub use plan::IndexedPlan;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IterAxis<I> {
    iter: I,
    axis: usize,
}

impl<I> IterAxis<I> {
    #[inline]
    pub(crate) const fn new(iter: I, axis: usize) -> Self {
        Self { iter, axis }
    }

    #[inline]
    #[must_use]
    pub const fn axis(&self) -> usize {
        self.axis
    }

    #[inline]
    #[must_use]
    pub fn into_inner(self) -> I {
        self.iter
    }

    #[inline]
    #[must_use]
    pub fn split_at(self, index: usize) -> Option<(I, I)>
    where
        I: SplitNdIter,
    {
        self.iter.split_at(self.axis, index)
    }
}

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

pub trait NdIter: Sized {
    type Item;
    type Shape: IndexOwned;

    #[must_use]
    fn shape(&self) -> &Self::Shape;

    fn try_fold_indexed<B, F>(self, init: B, f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>;

    #[inline]
    #[must_use]
    fn axis(self, axis: usize) -> Option<IterAxis<Self>> {
        (axis < self.shape().ndim()).then(|| IterAxis::new(self, axis))
    }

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

    #[inline]
    fn try_collect_into<Dst>(self, dst: &mut Dst) -> Result<(), CollectError>
    where
        Dst: NdSink<Self::Item, Self::Shape> + ?Sized,
    {
        dst.try_collect_from(self)
    }

    #[inline]
    fn try_collect_into_uninit<Dst>(self, dst: Dst) -> Result<Dst::Initialized, CollectError>
    where
        Self: TrustedNdIter,
        Dst: NdSinkUninit<Self::Item, Self::Shape>,
    {
        dst.try_collect_from_uninit(self)
    }

    #[inline]
    fn try_scatter_into<L>(self, dst: &mut [Self::Item], placement: &L) -> Result<(), CollectError>
    where
        L: Layout<Shape = Self::Shape, Index = <Self::Shape as IndexSpace>::Index>,
    {
        collect::try_scatter_into_slice(self, dst, placement)
    }

    #[inline]
    fn try_scatter_into_uninit<'a, L>(
        self,
        dst: &'a mut [MaybeUninit<Self::Item>],
        placement: &DensePlacement<L>,
    ) -> Result<&'a mut [Self::Item], CollectError>
    where
        Self: TrustedNdIter,
        L: Layout<Shape = Self::Shape, Index = <Self::Shape as IndexSpace>::Index>,
    {
        collect::try_scatter_into_uninit_slice(self, dst, placement)
    }
}

pub trait OrderedNdIter: NdIter + IntoIterator<Item = <Self as NdIter>::Item> {
    #[must_use]
    fn order(&self) -> Order;
}

pub unsafe trait TrustedNdIter: NdIter {}

pub trait SplitNdIter: NdIter {
    #[must_use]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)>;
}
