use core::fmt;
use core::iter::FusedIterator;
use core::ops::ControlFlow;

use nd_layout::{IndexSpace, Indices, IndicesIter, IterInOrder, Order};

use crate::{IndexOwned, NdIter, OrderedNdIter, SplitNdIter, TrustedNdIter};

pub struct Map<I, F> {
    inner: I,
    f: F,
}

impl<I: fmt::Debug, F> fmt::Debug for Map<I, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Map")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl<I, F> Map<I, F> {
    #[inline]
    pub(crate) const fn new(inner: I, f: F) -> Self {
        Self { inner, f }
    }
}

impl<I, U, F> NdIter for Map<I, F>
where
    I: NdIter,
    F: FnMut(I::Item) -> U,
{
    type Item = U;
    type Shape = I::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.inner.shape()
    }

    #[inline]
    fn try_fold<B, G>(self, init: B, mut f: G) -> ControlFlow<B, B>
    where
        G: FnMut(B, Self::Item) -> ControlFlow<B, B>,
    {
        let mut map = self.f;
        self.inner.try_fold(init, |acc, item| f(acc, map(item)))
    }

    #[inline]
    fn fold_indexed<B, G>(self, init: B, mut f: G) -> B
    where
        G: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        let mut map = self.f;
        self.inner
            .fold_indexed(init, |acc, idx, item| f(acc, idx, map(item)))
    }

    #[inline]
    fn try_fold_indexed<B, G>(self, init: B, mut f: G) -> ControlFlow<B, B>
    where
        G: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let mut map = self.f;
        self.inner
            .try_fold_indexed(init, |acc, idx, item| f(acc, idx, map(item)))
    }
}

// SAFETY: `Map` preserves the exact index sequence of `self.inner`.
unsafe impl<I, U, F> TrustedNdIter for Map<I, F>
where
    I: TrustedNdIter,
    F: FnMut(I::Item) -> U,
{
}

impl<I, U, F> SplitNdIter for Map<I, F>
where
    I: SplitNdIter,
    F: FnMut(I::Item) -> U + Clone,
{
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.inner.split_at(axis, index)?;
        Some((
            Self {
                inner: left,
                f: self.f.clone(),
            },
            Self {
                inner: right,
                f: self.f,
            },
        ))
    }
}

impl<I, U, F> IntoIterator for Map<I, F>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> U,
{
    type Item = U;
    type IntoIter = core::iter::Map<I::IntoIter, F>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.inner.into_iter().map(self.f)
    }
}

impl<I, U, F> OrderedNdIter for Map<I, F>
where
    I: OrderedNdIter,
    F: FnMut(<I as NdIter>::Item) -> U,
{
    #[inline]
    fn order(&self) -> Order {
        self.inner.order()
    }
}

#[derive(Clone, Debug)]
pub struct Indexed<I> {
    inner: I,
}

impl<I> Indexed<I> {
    #[inline]
    pub(crate) const fn new(inner: I) -> Self {
        Self { inner }
    }
}

impl<I: NdIter> NdIter for Indexed<I> {
    type Item = (<I::Shape as IndexOwned>::OwnedIndex, I::Item);
    type Shape = I::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.inner.shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        self.inner.fold_indexed(init, |acc, idx, item| {
            f(acc, (I::Shape::own_index(idx), item))
        })
    }

    #[inline]
    fn fold_indexed<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        self.inner.fold_indexed(init, |acc, idx, item| {
            f(acc, idx, (I::Shape::own_index(idx), item))
        })
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        self.inner.try_fold_indexed(init, |acc, idx, item| {
            let owned = I::Shape::own_index(idx);
            f(acc, idx, (owned, item))
        })
    }
}

// SAFETY: `Indexed` preserves the exact index sequence of `self.inner`.
unsafe impl<I: TrustedNdIter> TrustedNdIter for Indexed<I> {}

impl<I: SplitNdIter> SplitNdIter for Indexed<I> {
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.inner.split_at(axis, index)?;
        Some((Self { inner: left }, Self { inner: right }))
    }
}

#[derive(Clone, Debug)]
pub struct IndexedIntoIter<It, Sh> {
    iter: It,
    indices: IndicesIter<Sh>,
}

impl<It, Sh> Iterator for IndexedIntoIter<It, Sh>
where
    It: Iterator,
    IndicesIter<Sh>: Iterator,
{
    type Item = (<IndicesIter<Sh> as Iterator>::Item, It::Item);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.indices.next()?;
        let item = self.iter.next()?;
        Some((idx, item))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let (a_lo, a_hi) = self.indices.size_hint();
        let (b_lo, b_hi) = self.iter.size_hint();
        let lo = a_lo.min(b_lo);
        let hi = match (a_hi, b_hi) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        (lo, hi)
    }
}

impl<It, Sh> FusedIterator for IndexedIntoIter<It, Sh>
where
    It: FusedIterator,
    IndicesIter<Sh>: FusedIterator,
{
}

impl<I> IntoIterator for Indexed<I>
where
    I: OrderedNdIter,
    I::Shape: Clone,
    Indices<I::Shape>: From<I::Shape> + IterInOrder<I::Shape>,
    IndicesIter<I::Shape>: Iterator<Item = <I::Shape as IndexOwned>::OwnedIndex>,
{
    type Item = (<I::Shape as IndexOwned>::OwnedIndex, <I as NdIter>::Item);
    type IntoIter = IndexedIntoIter<<I as IntoIterator>::IntoIter, I::Shape>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        let order = self.inner.order();
        let indices = Indices::from(self.inner.shape().clone()).iter_in(order);
        IndexedIntoIter {
            iter: self.inner.into_iter(),
            indices,
        }
    }
}

impl<I> OrderedNdIter for Indexed<I>
where
    I: OrderedNdIter,
    I::Shape: Clone,
    Indices<I::Shape>: From<I::Shape> + IterInOrder<I::Shape>,
    IndicesIter<I::Shape>: Iterator<Item = <I::Shape as IndexOwned>::OwnedIndex>,
{
    #[inline]
    fn order(&self) -> Order {
        self.inner.order()
    }
}
