use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ops::ControlFlow;

use nd_iter::{
    CollectError, IndexedPlan, IntoNdIter, NdIter, NdSink, NdSinkUninit, OrderedNdIter,
    SplitNdIter, TrustedNdIter,
};
use nd_layout::{
    AffinePlan, AxisStrides, ConstRank, Extent, IndexOwned, IndexSpace, Indices, IndicesIter,
    IterInOrder, LanePlan, Layout, Offsets, Order, Ranked, SplitAt, TilePlan, Traverse,
    fold_disjoint_runs, fold_runs, has_disjoint_strides,
};
use nd_storage::{Cursor, CursorMut, CursorStorageMut, PtrCursor, StableStorage};

use crate::placed::{CursorBounds, Exclusive, Shared};
use crate::{
    Array, ArrayRef, ArrayView, ArrayViewMut, OffsetIter, OffsetIterMut, TileIter, TileIterMut,
    Tiles, TilesMut,
};

#[derive(Clone, Copy)]
enum Access {
    Shared,
    Exclusive,
}

#[inline]
fn checked_indexed_plan<L>(
    access: Access,
    layout: &L,
    order: Option<Order>,
) -> Option<IndexedPlan<L::NDim>>
where
    L: AxisStrides,
{
    let plan = match order {
        Some(order) => IndexedPlan::ordered(layout.shape(), order, |axis| layout.axis_stride(axis)),
        None => IndexedPlan::unordered(layout.shape(), |axis| layout.axis_stride(axis)),
    }?;
    let stays_inside = match (plan.extent(), layout.extent()) {
        (None, _) => true,
        (Some(child), Some(parent)) => parent.contains(&child),
        (Some(_), None) => false,
    };
    let is_disjoint = match access {
        Access::Shared => true,
        Access::Exclusive => has_disjoint_strides(layout),
    };
    (stays_inside && is_disjoint).then_some(plan)
}

#[inline]
fn try_fold_layout_indexed<L, B, F>(
    access: Access,
    layout: &L,
    order: Option<Order>,
    mut init: B,
    mut f: F,
) -> ControlFlow<B, B>
where
    L: AxisStrides,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
    F: FnMut(B, &<L::Shape as IndexSpace>::Index, isize) -> ControlFlow<B, B>,
{
    if let Some(plan) = checked_indexed_plan(access, layout, order) {
        return plan.try_fold(layout.shape(), init, f);
    }
    let indices = Indices::from(layout.shape().clone()).iter_in(order.unwrap_or(Order::RowMajor));
    for owned in indices {
        let offset = layout.offset_unchecked(Borrow::<L::Index>::borrow(&owned));
        match f(init, owned.borrow(), offset) {
            ControlFlow::Continue(next) => init = next,
            ControlFlow::Break(done) => return ControlFlow::Break(done),
        }
    }
    ControlFlow::Continue(init)
}

#[inline]
fn fold_layout_indexed<L, B, F>(
    access: Access,
    layout: &L,
    order: Option<Order>,
    mut init: B,
    mut f: F,
) -> B
where
    L: AxisStrides,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
    F: FnMut(B, &<L::Shape as IndexSpace>::Index, isize) -> B,
{
    if let Some(plan) = checked_indexed_plan(access, layout, order) {
        return plan.fold(layout.shape(), init, f);
    }
    let indices = Indices::from(layout.shape().clone()).iter_in(order.unwrap_or(Order::RowMajor));
    for owned in indices {
        let offset = layout.offset_unchecked(Borrow::<L::Index>::borrow(&owned));
        init = f(init, owned.borrow(), offset);
    }
    init
}

pub struct ArrayIntoIter<'a, C: Cursor, L: Layout> {
    cursor: C,
    offsets: Offsets<L>,
    _marker: PhantomData<&'a C>,
}

impl<C: Cursor, L: Layout> fmt::Debug for ArrayIntoIter<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayIntoIter").finish_non_exhaustive()
    }
}

impl<'a, C: Cursor + 'a, L: Layout> Iterator for ArrayIntoIter<'a, C, L> {
    type Item = C::Item<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.offsets.next()?;
        let mut cursor = self.cursor;
        // SAFETY: `offset` came from `L::into_offsets` on a validated `ArrayView`.
        unsafe { cursor.advance(offset) };
        // SAFETY: cursor points to a valid element within the borrowed view.
        Some(unsafe { cursor.read() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }
}

pub struct ArrayIntoIterMut<'a, C: CursorMut, L: Layout> {
    cursor: C,
    offsets: Offsets<L>,
    _marker: PhantomData<&'a mut C>,
}

impl<C: CursorMut, L: Layout> fmt::Debug for ArrayIntoIterMut<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayIntoIterMut").finish_non_exhaustive()
    }
}

impl<'a, C: CursorMut + 'a, L: Layout> Iterator for ArrayIntoIterMut<'a, C, L> {
    type Item = C::ItemMut<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.offsets.next()?;
        let mut cursor = self.cursor;
        // SAFETY: `offset` came from `L::into_offsets` on a validated unique `ArrayViewMut`.
        unsafe { cursor.advance(offset) };
        // SAFETY: unique mutable layout guarantees non-aliasing access.
        Some(unsafe { cursor.read_mut() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }
}

pub struct ArrayOrdIter<'a, C: Cursor, L: Layout> {
    view: ArrayView<'a, C, L>,
    order: Order,
}

impl<C: Cursor, L: Layout> fmt::Debug for ArrayOrdIter<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayOrdIter")
            .field("order", &self.order)
            .finish_non_exhaustive()
    }
}

pub struct ArrayUnordIter<'a, C: Cursor, L: Layout> {
    view: ArrayView<'a, C, L>,
}

impl<'a, C: Cursor, L: Layout> ArrayUnordIter<'a, C, L> {
    #[inline]
    pub(crate) const fn new(view: ArrayView<'a, C, L>) -> Self {
        Self { view }
    }
}

impl<C: Cursor, L: Layout> fmt::Debug for ArrayUnordIter<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayUnordIter").finish_non_exhaustive()
    }
}

impl<'a, C, L> NdIter for ArrayOrdIter<'a, C, L>
where
    C: Cursor + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    type Item = C::Item<'a>;
    type Shape = L::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.view.layout().shape()
    }

    #[inline]
    fn try_fold<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, Self::Item) -> ControlFlow<B, B>,
    {
        let (base, layout) = self.view.into_parts();
        let mut acc = init;
        for offset in Offsets::new(layout, self.order) {
            let mut cursor = base;
            // SAFETY: `offset` is produced by `layout.into_offsets` on a validated view.
            unsafe { cursor.advance(offset) };
            // SAFETY: cursor points to a valid element within the view's lifetime `'a`.
            let item = unsafe { cursor.read() };
            match f(acc, item) {
                ControlFlow::Continue(next) => acc = next,
                ControlFlow::Break(done) => return ControlFlow::Break(done),
            }
        }
        ControlFlow::Continue(acc)
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let (base, layout) = self.view.into_parts();
        fold_runs(&layout, Some(self.order), init, |acc, run| {
            let mut cursor = base;
            // SAFETY: `offset` is the start of a valid run within the view.
            unsafe { cursor.advance(run.offset) };
            // SAFETY: the run of `len` elements at `stride` is valid within the view.
            unsafe { cursor.fold_run(run.len, run.stride, acc, &mut f) }
        })
    }

    #[inline]
    fn fold_indexed<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        let (base, layout) = self.view.into_parts();
        fold_layout_indexed(
            Access::Shared,
            &layout,
            Some(self.order),
            init,
            |acc, idx, offset| {
                let mut cursor = base;
                // SAFETY: `offset` is a valid in-bounds offset from `layout`.
                unsafe { cursor.advance(offset) };
                // SAFETY: cursor points to a valid element within `'a`.
                let item = unsafe { cursor.read() };
                f(acc, idx, item)
            },
        )
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let (base, layout) = self.view.into_parts();
        try_fold_layout_indexed(
            Access::Shared,
            &layout,
            Some(self.order),
            init,
            |acc, idx, offset| {
                let mut cursor = base;
                // SAFETY: `offset` is a valid in-bounds offset from `layout`.
                unsafe { cursor.advance(offset) };
                // SAFETY: cursor points to a valid element within `'a`.
                let item = unsafe { cursor.read() };
                f(acc, idx, item)
            },
        )
    }
}

// SAFETY: `Indices::iter_in` visits every coordinate in `0..shape` exactly once.
unsafe impl<'a, C, L> TrustedNdIter for ArrayOrdIter<'a, C, L>
where
    C: Cursor + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
}

impl<'a, C, L> SplitNdIter for ArrayOrdIter<'a, C, L>
where
    C: Cursor + 'a,
    L: Traverse + SplitAt<Part = L>,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.view.try_split_at(axis, index)?;
        Some((
            Self {
                view: left,
                order: self.order,
            },
            Self {
                view: right,
                order: self.order,
            },
        ))
    }
}

impl<'a, C: Cursor + 'a, L: Traverse> IntoIterator for ArrayOrdIter<'a, C, L> {
    type Item = C::Item<'a>;
    type IntoIter = ArrayIntoIter<'a, C, L>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        let (cursor, layout) = self.view.into_parts();
        ArrayIntoIter {
            cursor,
            offsets: Offsets::new(layout, self.order),
            _marker: PhantomData,
        }
    }
}

impl<'a, C, L> OrderedNdIter for ArrayOrdIter<'a, C, L>
where
    C: Cursor + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn order(&self) -> Order {
        self.order
    }
}

impl<'a, C, L> NdIter for ArrayUnordIter<'a, C, L>
where
    C: Cursor + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    type Item = C::Item<'a>;
    type Shape = L::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.view.layout().shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let (base, layout) = self.view.into_parts();
        fold_runs(&layout, None, init, |acc, run| {
            let mut cursor = base;
            // SAFETY: `offset` is the start of a valid run within the view.
            unsafe { cursor.advance(run.offset) };
            // SAFETY: the run of `len` elements at `stride` is valid within the view.
            unsafe { cursor.fold_run(run.len, run.stride, acc, &mut f) }
        })
    }

    #[inline]
    fn fold_indexed<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        let (base, layout) = self.view.into_parts();
        fold_layout_indexed(Access::Shared, &layout, None, init, |acc, idx, offset| {
            let mut cursor = base;
            // SAFETY: `offset` is a valid in-bounds offset from `layout`.
            unsafe { cursor.advance(offset) };
            // SAFETY: cursor points to a valid element within `'a`.
            let item = unsafe { cursor.read() };
            f(acc, idx, item)
        })
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let (base, layout) = self.view.into_parts();
        try_fold_layout_indexed(Access::Shared, &layout, None, init, |acc, idx, offset| {
            let mut cursor = base;
            // SAFETY: `offset` is a valid in-bounds offset from `layout`.
            unsafe { cursor.advance(offset) };
            // SAFETY: cursor points to a valid element within `'a`.
            let item = unsafe { cursor.read() };
            f(acc, idx, item)
        })
    }
}

// SAFETY: `Indices::iter_in` visits every coordinate in `0..shape` exactly once.
unsafe impl<'a, C, L> TrustedNdIter for ArrayUnordIter<'a, C, L>
where
    C: Cursor + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
}

impl<'a, C, L> SplitNdIter for ArrayUnordIter<'a, C, L>
where
    C: Cursor + 'a,
    L: Traverse + SplitAt<Part = L>,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.view.try_split_at(axis, index)?;
        Some((Self { view: left }, Self { view: right }))
    }
}

impl<'a, C, L> IntoNdIter for ArrayView<'a, C, L>
where
    C: Cursor + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    type Item = C::Item<'a>;
    type Shape = L::Shape;
    type Ord = ArrayOrdIter<'a, C, L>;
    type Unord = ArrayUnordIter<'a, C, L>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        ArrayOrdIter { view: self, order }
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        ArrayUnordIter { view: self }
    }
}

impl<'a, C, L> IntoNdIter for &'a ArrayRef<C, L>
where
    C: Cursor + 'a,
    L: Traverse + Clone,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    type Item = C::Item<'a>;
    type Shape = L::Shape;
    type Ord = ArrayOrdIter<'a, C, L>;
    type Unord = ArrayUnordIter<'a, C, L>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        self.view().into_iter_ord(order)
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        self.view().into_iter_unord()
    }
}

pub struct ArrayOrdIterMut<'a, C: CursorMut, L: Layout> {
    view: ArrayViewMut<'a, C, L>,
    order: Order,
}

impl<C: CursorMut, L: Layout> fmt::Debug for ArrayOrdIterMut<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayOrdIterMut")
            .field("order", &self.order)
            .finish_non_exhaustive()
    }
}

pub struct ArrayUnordIterMut<'a, C: CursorMut, L: Layout> {
    view: ArrayViewMut<'a, C, L>,
}

impl<'a, C: CursorMut, L: Layout> ArrayUnordIterMut<'a, C, L> {
    #[inline]
    pub(crate) const fn new(view: ArrayViewMut<'a, C, L>) -> Self {
        Self { view }
    }
}

impl<C: CursorMut, L: Layout> fmt::Debug for ArrayUnordIterMut<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayUnordIterMut").finish_non_exhaustive()
    }
}

impl<'a, C, L> NdIter for ArrayOrdIterMut<'a, C, L>
where
    C: CursorMut + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    type Item = C::ItemMut<'a>;
    type Shape = L::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.view.layout().shape()
    }

    #[inline]
    fn try_fold<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, Self::Item) -> ControlFlow<B, B>,
    {
        let (base, layout) = self.view.into_parts();
        let mut acc = init;
        for offset in Offsets::disjoint(layout, self.order) {
            let mut cursor = base;
            // SAFETY: `offset` came from `layout.into_offsets` on a unique mutable view.
            unsafe { cursor.advance(offset) };
            // SAFETY: unique mutable layout guarantees non-aliasing access.
            let item = unsafe { cursor.read_mut() };
            match f(acc, item) {
                ControlFlow::Continue(next) => acc = next,
                ControlFlow::Break(done) => return ControlFlow::Break(done),
            }
        }
        ControlFlow::Continue(acc)
    }

    #[inline]
    fn fold_indexed<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        let (base, layout) = self.view.into_parts();
        fold_layout_indexed(
            Access::Exclusive,
            &layout,
            Some(self.order),
            init,
            |acc, idx, offset| {
                let mut cursor = base;
                // SAFETY: `offset` is a valid in-bounds offset from `layout`.
                unsafe { cursor.advance(offset) };
                // SAFETY: unique mutable layout guarantees non-aliasing access.
                let item = unsafe { cursor.read_mut() };
                f(acc, idx, item)
            },
        )
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let (base, layout) = self.view.into_parts();
        try_fold_layout_indexed(
            Access::Exclusive,
            &layout,
            Some(self.order),
            init,
            |acc, idx, offset| {
                let mut cursor = base;
                // SAFETY: `offset` is a valid in-bounds offset from `layout`.
                unsafe { cursor.advance(offset) };
                // SAFETY: unique mutable layout guarantees non-aliasing access.
                let item = unsafe { cursor.read_mut() };
                f(acc, idx, item)
            },
        )
    }
}

// SAFETY: `Indices::iter_in` visits every coordinate in `0..shape` exactly once.
unsafe impl<'a, C, L> TrustedNdIter for ArrayOrdIterMut<'a, C, L>
where
    C: CursorMut + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
}

impl<'a, C, L> SplitNdIter for ArrayOrdIterMut<'a, C, L>
where
    C: CursorMut + 'a,
    L: Traverse + SplitAt<Part = L>,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.view.try_split_at(axis, index)?;
        Some((
            Self {
                view: left,
                order: self.order,
            },
            Self {
                view: right,
                order: self.order,
            },
        ))
    }
}

impl<'a, C: CursorMut + 'a, L: Traverse> IntoIterator for ArrayOrdIterMut<'a, C, L> {
    type Item = C::ItemMut<'a>;
    type IntoIter = ArrayIntoIterMut<'a, C, L>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        let (cursor, layout) = self.view.into_parts();
        ArrayIntoIterMut {
            cursor,
            offsets: Offsets::disjoint(layout, self.order),
            _marker: PhantomData,
        }
    }
}

impl<'a, C, L> OrderedNdIter for ArrayOrdIterMut<'a, C, L>
where
    C: CursorMut + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn order(&self) -> Order {
        self.order
    }
}

impl<'a, C, L> NdIter for ArrayUnordIterMut<'a, C, L>
where
    C: CursorMut + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    type Item = C::ItemMut<'a>;
    type Shape = L::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.view.layout().shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let (base, layout) = self.view.into_parts();
        fold_disjoint_runs(&layout, None, init, |mut acc, run| {
            for step in 0..run.len {
                let mut cursor = base;
                let run_offset = run.offset_at(step);
                // SAFETY: `run_offset` is within a valid run of the unique mutable view.
                unsafe { cursor.advance(run_offset) };
                // SAFETY: unique mutable layout guarantees non-aliasing access.
                let item = unsafe { cursor.read_mut() };
                acc = f(acc, item);
            }
            acc
        })
    }

    #[inline]
    fn fold_indexed<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        let (base, layout) = self.view.into_parts();
        fold_layout_indexed(
            Access::Exclusive,
            &layout,
            None,
            init,
            |acc, idx, offset| {
                let mut cursor = base;
                // SAFETY: `offset` is a valid in-bounds offset from `layout`.
                unsafe { cursor.advance(offset) };
                // SAFETY: unique mutable layout guarantees non-aliasing access.
                let item = unsafe { cursor.read_mut() };
                f(acc, idx, item)
            },
        )
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let (base, layout) = self.view.into_parts();
        try_fold_layout_indexed(
            Access::Exclusive,
            &layout,
            None,
            init,
            |acc, idx, offset| {
                let mut cursor = base;
                // SAFETY: `offset` is a valid in-bounds offset from `layout`.
                unsafe { cursor.advance(offset) };
                // SAFETY: unique mutable layout guarantees non-aliasing access.
                let item = unsafe { cursor.read_mut() };
                f(acc, idx, item)
            },
        )
    }
}

// SAFETY: `Indices::iter_in` visits every coordinate in `0..shape` exactly once.
unsafe impl<'a, C, L> TrustedNdIter for ArrayUnordIterMut<'a, C, L>
where
    C: CursorMut + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
}

impl<'a, C, L> SplitNdIter for ArrayUnordIterMut<'a, C, L>
where
    C: CursorMut + 'a,
    L: Traverse + SplitAt<Part = L>,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.view.try_split_at(axis, index)?;
        Some((Self { view: left }, Self { view: right }))
    }
}

impl<'a, C, L> IntoNdIter for ArrayViewMut<'a, C, L>
where
    C: CursorMut + 'a,
    L: Traverse,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    type Item = C::ItemMut<'a>;
    type Shape = L::Shape;
    type Ord = ArrayOrdIterMut<'a, C, L>;
    type Unord = ArrayUnordIterMut<'a, C, L>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        ArrayOrdIterMut { view: self, order }
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        ArrayUnordIterMut { view: self }
    }
}

impl<'a, C, L> IntoNdIter for &'a mut ArrayRef<C, L>
where
    C: CursorMut + 'a,
    L: Traverse + Clone,
    L::Shape: IndexOwned + Clone,
    Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    IndicesIter<L::Shape>: Iterator<Item = <L::Shape as IndexOwned>::OwnedIndex>,
    <L::Shape as IndexOwned>::OwnedIndex:
        Borrow<L::Index> + Borrow<<L::Shape as IndexSpace>::Index>,
{
    type Item = C::ItemMut<'a>;
    type Shape = L::Shape;
    type Ord = ArrayOrdIterMut<'a, C, L>;
    type Unord = ArrayUnordIterMut<'a, C, L>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        self.view_mut().into_iter_ord(order)
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        self.view_mut().into_iter_unord()
    }
}

// --- 1-D degenerate-order IntoIterator impls (ConstRank<1>) ---

impl<C: Cursor, L: Layout<NDim = ConstRank<1>>> ArrayRef<C, L> {
    #[inline]
    pub fn iter(&self) -> OffsetIter<'_, C, L>
    where
        L: Traverse,
    {
        self.iter_ord(Order::RowMajor)
    }
}

impl<C: CursorMut, L: Layout<NDim = ConstRank<1>>> ArrayRef<C, L> {
    #[inline]
    pub fn iter_mut(&mut self) -> OffsetIterMut<'_, C, L>
    where
        L: Traverse,
    {
        self.iter_ord_mut(Order::RowMajor)
    }
}

impl<'a, C: Cursor + 'a, L: Traverse<NDim = ConstRank<1>>> IntoIterator for &'a ArrayRef<C, L> {
    type Item = C::Item<'a>;
    type IntoIter = OffsetIter<'a, C, L>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, C: CursorMut + 'a, L: Traverse<NDim = ConstRank<1>>> IntoIterator
    for &'a mut ArrayRef<C, L>
{
    type Item = C::ItemMut<'a>;
    type IntoIter = OffsetIterMut<'a, C, L>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<'a, C: Cursor + 'a, L: Traverse<NDim = ConstRank<1>>> IntoIterator for ArrayView<'a, C, L> {
    type Item = C::Item<'a>;
    type IntoIter = ArrayIntoIter<'a, C, L>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        let (cursor, layout) = self.into_parts();
        ArrayIntoIter {
            cursor,
            offsets: Offsets::new(layout, Order::RowMajor),
            _marker: PhantomData,
        }
    }
}

impl<'a, C: CursorMut + 'a, L: Traverse<NDim = ConstRank<1>>> IntoIterator
    for ArrayViewMut<'a, C, L>
{
    type Item = C::ItemMut<'a>;
    type IntoIter = ArrayIntoIterMut<'a, C, L>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        let (cursor, layout) = self.into_parts();
        ArrayIntoIterMut {
            cursor,
            offsets: Offsets::disjoint(layout, Order::RowMajor),
            _marker: PhantomData,
        }
    }
}

// --- NdSink / NdSinkUninit destination impls ---

impl<T, L> NdSink<T, L::Shape> for ArrayRef<PtrCursor<T>, L>
where
    L: Layout,
    L::Shape: IndexOwned,
    <L::Shape as IndexSpace>::Index: Borrow<L::Index>,
{
    #[inline]
    fn try_collect_from<I>(&mut self, iter: I) -> Result<(), CollectError>
    where
        I: NdIter<Item = T, Shape = L::Shape>,
    {
        if self.layout().shape() != iter.shape() {
            return Err(CollectError::ShapeMismatch);
        }
        let base = self.cursor();
        let layout = self.layout();
        iter.for_each_indexed(|idx, item| {
            let offset = layout.offset_unchecked(idx.borrow());
            let mut cursor = base;
            // SAFETY: `shapes_equal` verified `idx` is in `0..layout.shape()`.
            unsafe { cursor.advance(offset) };
            // SAFETY: `&mut ArrayRef` guarantees unique mutable access to every element.
            let slot = unsafe { cursor.read_mut() };
            *slot = item;
        });
        Ok(())
    }
}

impl<T, L> NdSink<T, L::Shape> for ArrayViewMut<'_, PtrCursor<T>, L>
where
    L: Layout,
    L::Shape: IndexOwned,
    <L::Shape as IndexSpace>::Index: Borrow<L::Index>,
{
    #[inline]
    fn try_collect_from<I>(&mut self, iter: I) -> Result<(), CollectError>
    where
        I: NdIter<Item = T, Shape = L::Shape>,
    {
        (**self).try_collect_from(iter)
    }
}

impl<T, O, L> NdSink<T, L::Shape> for Array<O, L>
where
    O: StableStorage<Cursor = PtrCursor<T>> + CursorStorageMut,
    L: Layout,
    L::Shape: IndexOwned,
    <L::Shape as IndexSpace>::Index: Borrow<L::Index>,
{
    #[inline]
    fn try_collect_from<I>(&mut self, iter: I) -> Result<(), CollectError>
    where
        I: NdIter<Item = T, Shape = L::Shape>,
    {
        (**self).try_collect_from(iter)
    }
}

impl<'a, T, L> NdSinkUninit<T, L::Shape> for ArrayViewMut<'a, PtrCursor<MaybeUninit<T>>, L>
where
    L: Layout,
    L::Shape: IndexOwned,
    <L::Shape as IndexSpace>::Index: Borrow<L::Index>,
{
    type Initialized = ArrayViewMut<'a, PtrCursor<T>, L>;

    #[inline]
    fn try_collect_from_uninit<I>(self, iter: I) -> Result<Self::Initialized, CollectError>
    where
        I: TrustedNdIter<Item = T, Shape = L::Shape>,
    {
        if self.layout().shape() != iter.shape() {
            return Err(CollectError::ShapeMismatch);
        }
        let (base, layout) = self.into_parts();
        iter.for_each_indexed(|idx, item| {
            let offset = layout.offset_unchecked(idx.borrow());
            let mut cursor = base;
            // SAFETY: `shapes_equal` verified `idx` is in `0..layout.shape()`.
            unsafe { cursor.advance(offset) };
            // SAFETY: unique mutable layout guarantees non-aliasing access to each slot.
            let slot = unsafe { cursor.read_mut() };
            slot.write(item);
        });
        let init_cursor = PtrCursor::from_ptr(base.as_ptr().cast::<T>());
        // SAFETY: `iter: TrustedNdIter` visited and initialized every logical index
        // of `layout` exactly once, and `MaybeUninit<T>` has the same layout as `T`.
        Ok(unsafe { ArrayViewMut::from_raw_parts(init_cursor, layout) })
    }
}

// --- Subarray (Tiles / TilesMut) NdIter engines ---

pub struct TilesOrdIter<'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    tiles: Tiles<'a, C, OuterL, InnerL>,
    order: Order,
}

impl<C: Cursor, OuterL: Layout, InnerL: Layout> fmt::Debug for TilesOrdIter<'_, C, OuterL, InnerL> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TilesOrdIter")
            .field("order", &self.order)
            .finish_non_exhaustive()
    }
}

pub struct TilesUnordIter<'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    tiles: Tiles<'a, C, OuterL, InnerL>,
}

impl<C: Cursor, OuterL: Layout, InnerL: Layout> fmt::Debug
    for TilesUnordIter<'_, C, OuterL, InnerL>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TilesUnordIter").finish_non_exhaustive()
    }
}

impl<'a, C, OuterL, InnerL> NdIter for TilesOrdIter<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayView<'a, C, InnerL>;
    type Shape = OuterL::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.tiles.shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let (tiles, outer) = self.tiles.into_plan().into_spanned();
        fold_runs(&outer, Some(self.order), init, |mut acc, run| {
            for offset in run.offsets() {
                let Some(tile) = tiles.tile_at(offset) else {
                    break;
                };
                acc = f(acc, ArrayView::from(tile));
            }
            acc
        })
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let (tiles, outer) = self.tiles.into_plan().into_spanned();
        try_fold_layout_indexed(
            Access::Shared,
            &outer,
            Some(self.order),
            init,
            |acc, idx, offset| {
                let Some(tile) = tiles.tile_at(offset) else {
                    return ControlFlow::Continue(acc);
                };
                f(acc, idx, ArrayView::from(tile))
            },
        )
    }
}

// SAFETY: `Indices::iter_in` visits every tile coordinate in `0..outer.shape()` exactly once.
unsafe impl<'a, C, OuterL, InnerL> TrustedNdIter for TilesOrdIter<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
}

impl<'a, C, OuterL, InnerL> SplitNdIter for TilesOrdIter<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse + SplitAt<Part = OuterL>,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.tiles.try_split_at(axis, index)?;
        Some((
            Self {
                tiles: left,
                order: self.order,
            },
            Self {
                tiles: right,
                order: self.order,
            },
        ))
    }
}

impl<'a, C: Cursor + 'a, OuterL: Traverse, InnerL: Layout + Clone> IntoIterator
    for TilesOrdIter<'a, C, OuterL, InnerL>
{
    type Item = ArrayView<'a, C, InnerL>;
    type IntoIter = TileIter<'a, C, OuterL, InnerL>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.tiles.into_iter_in(self.order)
    }
}

impl<'a, C, OuterL, InnerL> OrderedNdIter for TilesOrdIter<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn order(&self) -> Order {
        self.order
    }
}

impl<'a, C, OuterL, InnerL> NdIter for TilesUnordIter<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayView<'a, C, InnerL>;
    type Shape = OuterL::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.tiles.shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let (tiles, outer) = self.tiles.into_plan().into_spanned();
        fold_runs(&outer, None, init, |mut acc, run| {
            for offset in run.offsets() {
                let Some(tile) = tiles.tile_at(offset) else {
                    break;
                };
                acc = f(acc, ArrayView::from(tile));
            }
            acc
        })
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let (tiles, outer) = self.tiles.into_plan().into_spanned();
        try_fold_layout_indexed(Access::Shared, &outer, None, init, |acc, idx, offset| {
            let Some(tile) = tiles.tile_at(offset) else {
                return ControlFlow::Continue(acc);
            };
            f(acc, idx, ArrayView::from(tile))
        })
    }
}

// SAFETY: `Indices::iter_in` visits every tile coordinate in `0..outer.shape()` exactly once.
unsafe impl<'a, C, OuterL, InnerL> TrustedNdIter for TilesUnordIter<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
}

impl<'a, C, OuterL, InnerL> SplitNdIter for TilesUnordIter<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse + SplitAt<Part = OuterL>,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.tiles.try_split_at(axis, index)?;
        Some((Self { tiles: left }, Self { tiles: right }))
    }
}

impl<'a, C, OuterL, InnerL> IntoNdIter for Tiles<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayView<'a, C, InnerL>;
    type Shape = OuterL::Shape;
    type Ord = TilesOrdIter<'a, C, OuterL, InnerL>;
    type Unord = TilesUnordIter<'a, C, OuterL, InnerL>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        TilesOrdIter { tiles: self, order }
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        TilesUnordIter { tiles: self }
    }
}

pub struct TilesOrdIterMut<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    tiles: TilesMut<'a, C, OuterL, InnerL>,
    order: Order,
}

impl<C: CursorMut, OuterL: Layout, InnerL: Layout> fmt::Debug
    for TilesOrdIterMut<'_, C, OuterL, InnerL>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TilesOrdIterMut")
            .field("order", &self.order)
            .finish_non_exhaustive()
    }
}

pub struct TilesUnordIterMut<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    tiles: TilesMut<'a, C, OuterL, InnerL>,
}

impl<C: CursorMut, OuterL: Layout, InnerL: Layout> fmt::Debug
    for TilesUnordIterMut<'_, C, OuterL, InnerL>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TilesUnordIterMut").finish_non_exhaustive()
    }
}

impl<'a, C, OuterL, InnerL> NdIter for TilesOrdIterMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayViewMut<'a, C, InnerL>;
    type Shape = OuterL::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.tiles.shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let (tiles, outer) = self.tiles.into_plan().into_spanned();
        fold_disjoint_runs(&outer, Some(self.order), init, |mut acc, run| {
            for offset in run.offsets() {
                let Some(tile) = (unsafe { tiles.tile_unchecked(offset) }) else {
                    break;
                };
                acc = f(acc, ArrayViewMut::from(tile));
            }
            acc
        })
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let (tiles, outer) = self.tiles.into_plan().into_spanned();
        try_fold_layout_indexed(
            Access::Exclusive,
            &outer,
            Some(self.order),
            init,
            |acc, idx, offset| {
                let Some(tile) = (unsafe { tiles.tile_unchecked(offset) }) else {
                    return ControlFlow::Continue(acc);
                };
                f(acc, idx, ArrayViewMut::from(tile))
            },
        )
    }
}

// SAFETY: `Indices::iter_in` visits every tile coordinate in `0..outer.shape()` exactly once.
unsafe impl<'a, C, OuterL, InnerL> TrustedNdIter for TilesOrdIterMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
}

impl<'a, C, OuterL, InnerL> SplitNdIter for TilesOrdIterMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'a,
    OuterL: Traverse + SplitAt<Part = OuterL>,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.tiles.try_split_at(axis, index)?;
        Some((
            Self {
                tiles: left,
                order: self.order,
            },
            Self {
                tiles: right,
                order: self.order,
            },
        ))
    }
}

impl<'a, C: CursorMut + 'a, OuterL: Traverse, InnerL: Layout + Clone> IntoIterator
    for TilesOrdIterMut<'a, C, OuterL, InnerL>
{
    type Item = ArrayViewMut<'a, C, InnerL>;
    type IntoIter = TileIterMut<'a, C, OuterL, InnerL>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.tiles.into_iter_in(self.order)
    }
}

impl<'a, C, OuterL, InnerL> OrderedNdIter for TilesOrdIterMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn order(&self) -> Order {
        self.order
    }
}

impl<'a, C, OuterL, InnerL> NdIter for TilesUnordIterMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayViewMut<'a, C, InnerL>;
    type Shape = OuterL::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.tiles.shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let (tiles, outer) = self.tiles.into_plan().into_spanned();
        fold_disjoint_runs(&outer, None, init, |mut acc, run| {
            for offset in run.offsets() {
                let Some(tile) = (unsafe { tiles.tile_unchecked(offset) }) else {
                    break;
                };
                acc = f(acc, ArrayViewMut::from(tile));
            }
            acc
        })
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let (tiles, outer) = self.tiles.into_plan().into_spanned();
        try_fold_layout_indexed(Access::Exclusive, &outer, None, init, |acc, idx, offset| {
            let Some(tile) = (unsafe { tiles.tile_unchecked(offset) }) else {
                return ControlFlow::Continue(acc);
            };
            f(acc, idx, ArrayViewMut::from(tile))
        })
    }
}

// SAFETY: `Indices::iter_in` visits every tile coordinate in `0..outer.shape()` exactly once.
unsafe impl<'a, C, OuterL, InnerL> TrustedNdIter for TilesUnordIterMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
}

impl<'a, C, OuterL, InnerL> SplitNdIter for TilesUnordIterMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'a,
    OuterL: Traverse + SplitAt<Part = OuterL>,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.tiles.try_split_at(axis, index)?;
        Some((Self { tiles: left }, Self { tiles: right }))
    }
}

impl<'a, C, OuterL, InnerL> IntoNdIter for TilesMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'a,
    OuterL: Traverse,
    InnerL: Layout + Clone,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayViewMut<'a, C, InnerL>;
    type Shape = OuterL::Shape;
    type Ord = TilesOrdIterMut<'a, C, OuterL, InnerL>;
    type Unord = TilesUnordIterMut<'a, C, OuterL, InnerL>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        TilesOrdIterMut { tiles: self, order }
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        TilesUnordIterMut { tiles: self }
    }
}

// --- Plan-once-for-tiles: amortizes inner layout planning across all tiles ---

/// A borrowed layout paired with a precomputed unordered [`AffinePlan`] so
/// repeated traversals across many tiles sharing the same `InnerL` pay
/// planning cost once and never clone `InnerL` per tile.
#[derive(Debug)]
pub struct PlannedLayout<'p, L: IndexSpace> {
    layout: &'p L,
    unord_plan: Option<&'p AffinePlan<L::NDim>>,
}

impl<L: IndexSpace> Copy for PlannedLayout<'_, L> {}

impl<L: IndexSpace> Clone for PlannedLayout<'_, L> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<L: IndexSpace> Ranked for PlannedLayout<'_, L> {
    type NDim = L::NDim;

    #[inline]
    fn ndim(&self) -> usize {
        self.layout.ndim()
    }
}

impl<L: IndexSpace> IndexSpace for PlannedLayout<'_, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.layout.shape()
    }

    #[inline]
    fn contains(&self, index: &Self::Index) -> bool {
        self.layout.contains(index)
    }
}

// SAFETY: `PlannedLayout` delegates all address, bounds, and uniqueness
// invariants directly to `self.layout`, and `unord_plan` was built from
// `self.layout`'s exact shape and strides.
unsafe impl<L: Layout> Layout for PlannedLayout<'_, L> {
    #[inline]
    fn offset(&self, index: &Self::Index) -> Option<isize> {
        self.layout.offset(index)
    }

    #[inline]
    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        self.layout.offset_unchecked(index)
    }

    #[inline]
    fn extent(&self) -> Option<Extent> {
        self.layout.extent()
    }

    #[inline]
    fn is_unique(&self) -> bool {
        self.layout.is_unique()
    }
}

impl<L: AxisStrides> AxisStrides for PlannedLayout<'_, L> {
    #[inline]
    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.layout.axis_stride(axis)
    }
}

impl<L: Traverse> Traverse for PlannedLayout<'_, L> {
    #[inline]
    fn cached_plan(&self, order: Option<Order>) -> Option<&AffinePlan<Self::NDim>> {
        match order {
            Some(order) => self.layout.cached_plan(Some(order)),
            None => self.unord_plan,
        }
    }

    #[inline]
    fn unordered_plan(&self) -> Option<AffinePlan<Self::NDim>> {
        self.unord_plan
            .cloned()
            .or_else(|| self.layout.unordered_plan())
    }

    #[inline]
    fn ordered_plan(&self, order: Order) -> Option<AffinePlan<Self::NDim>> {
        self.layout.ordered_plan(order)
    }

    #[inline]
    fn lane_plan(&self, axis: usize) -> Option<LanePlan<Self::NDim>> {
        self.layout.lane_plan(axis)
    }
}

type PlannedSpan<'p, InnerL> = TilePlan<Option<Extent>, PlannedLayout<'p, InnerL>>;

type PlannedParts<'p, Placement, OuterL> = (Placement, &'p OuterL);

type PlannedOffsets<'p, Placement, OuterL> = (Placement, Offsets<&'p OuterL>);

#[inline]
fn plan_inner<'p, C, OuterL, InnerL>(
    tiles: &'p CursorBounds<C, TilePlan<OuterL, InnerL>>,
    unord_plan: Option<&'p AffinePlan<InnerL::NDim>>,
) -> Option<CursorBounds<C, PlannedSpan<'p, InnerL>>>
where
    C: Cursor,
    OuterL: Layout,
    InnerL: Layout,
{
    let layout = tiles.inner().inner();
    let inner = PlannedLayout { layout, unord_plan };
    tiles.try_derive(|plan| Some((TilePlan::new(plan.outer().extent(), inner), 0)))
}

/// A [`Tiles`] handle with its inner tile layout planned once up front.
///
/// Works uniformly across all tiling forms (`exact_chunks`, `windows`, `lanes`,
/// `axis().windows()`, and stepped tiles). Iterating `&PlannedTiles` yields
/// `ArrayView<'a, C, PlannedLayout<'p, InnerL>>` with zero per-tile planning
/// and zero per-tile `InnerL::clone()`.
#[derive(Debug)]
pub struct PlannedTiles<'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    tiles: Shared<'a, C, TilePlan<OuterL, InnerL>>,
    unord_plan: Option<AffinePlan<InnerL::NDim>>,
}

impl<'a, C: Cursor, OuterL: Layout, InnerL: Layout> Tiles<'a, C, OuterL, InnerL> {
    /// Precomputes the inner tile traversal plan once so it is amortized
    /// across all tiles yielded by this collection.
    #[inline]
    pub fn plan(self) -> PlannedTiles<'a, C, OuterL, InnerL>
    where
        InnerL: Traverse,
    {
        let tiles = self.into_plan();
        let unord_plan = tiles.inner().inner().unordered_plan();
        PlannedTiles { tiles, unord_plan }
    }
}

impl<'a, C: Cursor, OuterL: Layout, InnerL: Layout> PlannedTiles<'a, C, OuterL, InnerL> {
    #[inline]
    pub fn shape(&self) -> &OuterL::Shape {
        self.tiles.inner().outer().shape()
    }

    #[inline]
    fn parts<'p>(
        &'p self,
    ) -> Option<PlannedParts<'p, Shared<'a, C, PlannedSpan<'p, InnerL>>, OuterL>> {
        let unord_plan = self.unord_plan.as_ref();
        let tiles = self.tiles.derive(|tiles| plan_inner(tiles, unord_plan))?;
        Some((tiles, self.tiles.inner().outer()))
    }
}

pub struct PlannedTilesIntoIter<'p, 'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    source: Option<PlannedOffsets<'p, Shared<'a, C, PlannedSpan<'p, InnerL>>, OuterL>>,
    _marker: PhantomData<&'a C>,
}

impl<'p, C: Cursor, OuterL: Layout + 'p, InnerL: Layout> fmt::Debug
    for PlannedTilesIntoIter<'p, '_, C, OuterL, InnerL>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlannedTilesIntoIter")
            .finish_non_exhaustive()
    }
}

impl<'p, 'a, C: Cursor + 'a, OuterL: Layout + 'p, InnerL: Layout> Iterator
    for PlannedTilesIntoIter<'p, 'a, C, OuterL, InnerL>
{
    type Item = ArrayView<'a, C, PlannedLayout<'p, InnerL>>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (tiles, offsets) = self.source.as_mut()?;
        let offset = offsets.next()?;
        let tile = tiles.tile_at(offset)?;
        Some(ArrayView::from(tile))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.source
            .as_ref()
            .map_or((0, Some(0)), |(_, offsets)| offsets.size_hint())
    }
}

#[derive(Debug)]
pub struct PlannedTilesOrdIter<'p, 'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    tiles: &'p PlannedTiles<'a, C, OuterL, InnerL>,
    order: Order,
}

#[derive(Debug)]
pub struct PlannedTilesUnordIter<'p, 'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    tiles: &'p PlannedTiles<'a, C, OuterL, InnerL>,
}

impl<'p, 'a, C, OuterL, InnerL> IntoIterator for PlannedTilesOrdIter<'p, 'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout,
{
    type Item = ArrayView<'a, C, PlannedLayout<'p, InnerL>>;
    type IntoIter = PlannedTilesIntoIter<'p, 'a, C, OuterL, InnerL>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        let source = self
            .tiles
            .parts()
            .map(|(tiles, outer)| (tiles, Offsets::new(outer, self.order)));
        PlannedTilesIntoIter {
            source,
            _marker: PhantomData,
        }
    }
}

impl<'p, 'a, C, OuterL, InnerL> NdIter for PlannedTilesOrdIter<'p, 'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayView<'a, C, PlannedLayout<'p, InnerL>>;
    type Shape = OuterL::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.tiles.shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return init;
        };
        fold_runs(outer, Some(self.order), init, |mut acc, run| {
            for offset in run.offsets() {
                let Some(tile) = tiles.tile_at(offset) else {
                    break;
                };
                acc = f(acc, ArrayView::from(tile));
            }
            acc
        })
    }

    #[inline]
    fn fold_indexed<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return init;
        };
        fold_layout_indexed(
            Access::Shared,
            outer,
            Some(self.order),
            init,
            |acc, idx, offset| {
                let Some(tile) = tiles.tile_at(offset) else {
                    return acc;
                };
                f(acc, idx, ArrayView::from(tile))
            },
        )
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return ControlFlow::Continue(init);
        };
        try_fold_layout_indexed(
            Access::Shared,
            outer,
            Some(self.order),
            init,
            |acc, idx, offset| {
                let Some(tile) = tiles.tile_at(offset) else {
                    return ControlFlow::Continue(acc);
                };
                f(acc, idx, ArrayView::from(tile))
            },
        )
    }
}

// SAFETY: `PlannedTilesOrdIter` visits every tile coordinate in `0..outer.shape()` exactly once.
unsafe impl<'a, C, OuterL, InnerL> TrustedNdIter for PlannedTilesOrdIter<'_, 'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
}

impl<'a, C, OuterL, InnerL> OrderedNdIter for PlannedTilesOrdIter<'_, 'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn order(&self) -> Order {
        self.order
    }
}

impl<'p, 'a, C, OuterL, InnerL> NdIter for PlannedTilesUnordIter<'p, 'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayView<'a, C, PlannedLayout<'p, InnerL>>;
    type Shape = OuterL::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.tiles.shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return init;
        };
        fold_runs(outer, None, init, |mut acc, run| {
            for offset in run.offsets() {
                let Some(tile) = tiles.tile_at(offset) else {
                    break;
                };
                acc = f(acc, ArrayView::from(tile));
            }
            acc
        })
    }

    #[inline]
    fn fold_indexed<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return init;
        };
        fold_layout_indexed(Access::Shared, outer, None, init, |acc, idx, offset| {
            let Some(tile) = tiles.tile_at(offset) else {
                return acc;
            };
            f(acc, idx, ArrayView::from(tile))
        })
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return ControlFlow::Continue(init);
        };
        try_fold_layout_indexed(Access::Shared, outer, None, init, |acc, idx, offset| {
            let Some(tile) = tiles.tile_at(offset) else {
                return ControlFlow::Continue(acc);
            };
            f(acc, idx, ArrayView::from(tile))
        })
    }
}

// SAFETY: `PlannedTilesUnordIter` visits every tile coordinate in `0..outer.shape()` exactly once.
unsafe impl<'a, C, OuterL, InnerL> TrustedNdIter
    for PlannedTilesUnordIter<'_, 'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
}

impl<'p, 'a, C, OuterL, InnerL> IntoNdIter for &'p PlannedTiles<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Traverse,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayView<'a, C, PlannedLayout<'p, InnerL>>;
    type Shape = OuterL::Shape;
    type Ord = PlannedTilesOrdIter<'p, 'a, C, OuterL, InnerL>;
    type Unord = PlannedTilesUnordIter<'p, 'a, C, OuterL, InnerL>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        PlannedTilesOrdIter { tiles: self, order }
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        PlannedTilesUnordIter { tiles: self }
    }
}

/// A [`TilesMut`] handle with its inner tile layout planned once up front.
///
/// Works uniformly across all disjoint mutable tiling forms (`exact_chunks_mut`,
/// `lanes_mut`, `axis().chunks_mut()`, etc.). Iterating `&mut PlannedTilesMut`
/// yields `ArrayViewMut<'p, C, PlannedLayout<'p, InnerL>>` with zero per-tile
/// planning and zero per-tile `InnerL::clone()`.
#[derive(Debug)]
pub struct PlannedTilesMut<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    tiles: Exclusive<'a, C, TilePlan<OuterL, InnerL>>,
    unord_plan: Option<AffinePlan<InnerL::NDim>>,
}

impl<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> TilesMut<'a, C, OuterL, InnerL> {
    /// Precomputes the inner tile traversal plan once so it is amortized
    /// across all mutable tiles yielded by this collection.
    #[inline]
    pub fn plan(self) -> PlannedTilesMut<'a, C, OuterL, InnerL>
    where
        InnerL: Traverse,
    {
        let tiles = self.into_plan();
        let unord_plan = tiles.inner().inner().unordered_plan();
        PlannedTilesMut { tiles, unord_plan }
    }
}

impl<C: CursorMut, OuterL: Layout, InnerL: Layout> PlannedTilesMut<'_, C, OuterL, InnerL> {
    #[inline]
    pub fn shape(&self) -> &OuterL::Shape {
        self.tiles.inner().outer().shape()
    }

    #[inline]
    fn parts(
        &mut self,
    ) -> Option<PlannedParts<'_, Exclusive<'_, C, PlannedSpan<'_, InnerL>>, OuterL>> {
        let unord_plan = self.unord_plan.as_ref();
        let mut outer = None;
        let tiles = self.tiles.reborrow(|tiles| {
            outer = Some(tiles.inner().outer());
            plan_inner(tiles, unord_plan)
        })?;
        Some((tiles, outer?))
    }
}

pub struct PlannedTilesIntoIterMut<'p, 'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    source: Option<PlannedOffsets<'p, Exclusive<'p, C, PlannedSpan<'p, InnerL>>, OuterL>>,
    _marker: PhantomData<&'a mut C>,
}

impl<'p, C: CursorMut, OuterL: Layout + 'p, InnerL: Layout> fmt::Debug
    for PlannedTilesIntoIterMut<'p, '_, C, OuterL, InnerL>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlannedTilesIntoIterMut")
            .finish_non_exhaustive()
    }
}

impl<'p, C: CursorMut + 'p, OuterL: Layout + 'p, InnerL: Layout> Iterator
    for PlannedTilesIntoIterMut<'p, '_, C, OuterL, InnerL>
{
    type Item = ArrayViewMut<'p, C, PlannedLayout<'p, InnerL>>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (tiles, offsets) = self.source.as_mut()?;
        let offset = offsets.next()?;
        let tile = unsafe { tiles.tile_unchecked(offset) }?;
        Some(ArrayViewMut::from(tile))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.source
            .as_ref()
            .map_or((0, Some(0)), |(_, offsets)| offsets.size_hint())
    }
}

#[derive(Debug)]
pub struct PlannedTilesOrdIterMut<'p, 'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    tiles: &'p mut PlannedTilesMut<'a, C, OuterL, InnerL>,
    order: Order,
}

#[derive(Debug)]
pub struct PlannedTilesUnordIterMut<'p, 'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    tiles: &'p mut PlannedTilesMut<'a, C, OuterL, InnerL>,
}

impl<'p, 'a, C, OuterL, InnerL> IntoIterator for PlannedTilesOrdIterMut<'p, 'a, C, OuterL, InnerL>
where
    C: CursorMut + 'p,
    OuterL: Traverse + 'p,
    InnerL: Layout,
{
    type Item = ArrayViewMut<'p, C, PlannedLayout<'p, InnerL>>;
    type IntoIter = PlannedTilesIntoIterMut<'p, 'a, C, OuterL, InnerL>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        let source = self
            .tiles
            .parts()
            .map(|(tiles, outer)| (tiles, Offsets::disjoint(outer, self.order)));
        PlannedTilesIntoIterMut {
            source,
            _marker: PhantomData,
        }
    }
}

impl<'p, C, OuterL, InnerL> NdIter for PlannedTilesOrdIterMut<'p, '_, C, OuterL, InnerL>
where
    C: CursorMut + 'p,
    OuterL: Traverse + 'p,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayViewMut<'p, C, PlannedLayout<'p, InnerL>>;
    type Shape = OuterL::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.tiles.shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return init;
        };
        fold_disjoint_runs(outer, Some(self.order), init, |mut acc, run| {
            for offset in run.offsets() {
                let Some(tile) = (unsafe { tiles.tile_unchecked(offset) }) else {
                    break;
                };
                acc = f(acc, ArrayViewMut::from(tile));
            }
            acc
        })
    }

    #[inline]
    fn fold_indexed<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return init;
        };
        fold_layout_indexed(
            Access::Exclusive,
            outer,
            Some(self.order),
            init,
            |acc, idx, offset| {
                let Some(tile) = (unsafe { tiles.tile_unchecked(offset) }) else {
                    return acc;
                };
                f(acc, idx, ArrayViewMut::from(tile))
            },
        )
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return ControlFlow::Continue(init);
        };
        try_fold_layout_indexed(
            Access::Exclusive,
            outer,
            Some(self.order),
            init,
            |acc, idx, offset| {
                let Some(tile) = (unsafe { tiles.tile_unchecked(offset) }) else {
                    return ControlFlow::Continue(acc);
                };
                f(acc, idx, ArrayViewMut::from(tile))
            },
        )
    }
}

impl<'p, C, OuterL, InnerL> OrderedNdIter for PlannedTilesOrdIterMut<'p, '_, C, OuterL, InnerL>
where
    C: CursorMut + 'p,
    OuterL: Traverse + 'p,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    #[inline]
    fn order(&self) -> Order {
        self.order
    }
}

// SAFETY: `PlannedTilesOrdIterMut` visits every tile coordinate in `0..outer.shape()` exactly once.
unsafe impl<'p, C, OuterL, InnerL> TrustedNdIter
    for PlannedTilesOrdIterMut<'p, '_, C, OuterL, InnerL>
where
    C: CursorMut + 'p,
    OuterL: Traverse + 'p,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
}

impl<'p, C, OuterL, InnerL> NdIter for PlannedTilesUnordIterMut<'p, '_, C, OuterL, InnerL>
where
    C: CursorMut + 'p,
    OuterL: Traverse + 'p,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayViewMut<'p, C, PlannedLayout<'p, InnerL>>;
    type Shape = OuterL::Shape;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.tiles.shape()
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return init;
        };
        fold_disjoint_runs(outer, None, init, |mut acc, run| {
            for offset in run.offsets() {
                let Some(tile) = (unsafe { tiles.tile_unchecked(offset) }) else {
                    break;
                };
                acc = f(acc, ArrayViewMut::from(tile));
            }
            acc
        })
    }

    #[inline]
    fn fold_indexed<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> B,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return init;
        };
        fold_layout_indexed(Access::Exclusive, outer, None, init, |acc, idx, offset| {
            let Some(tile) = (unsafe { tiles.tile_unchecked(offset) }) else {
                return acc;
            };
            f(acc, idx, ArrayViewMut::from(tile))
        })
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        let Some((tiles, outer)) = self.tiles.parts() else {
            return ControlFlow::Continue(init);
        };
        try_fold_layout_indexed(Access::Exclusive, outer, None, init, |acc, idx, offset| {
            let Some(tile) = (unsafe { tiles.tile_unchecked(offset) }) else {
                return ControlFlow::Continue(acc);
            };
            f(acc, idx, ArrayViewMut::from(tile))
        })
    }
}

// SAFETY: `PlannedTilesUnordIterMut` visits every tile coordinate in `0..outer.shape()` exactly once.
unsafe impl<'p, C, OuterL, InnerL> TrustedNdIter
    for PlannedTilesUnordIterMut<'p, '_, C, OuterL, InnerL>
where
    C: CursorMut + 'p,
    OuterL: Traverse + 'p,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
}

impl<'p, 'a, C, OuterL, InnerL> IntoNdIter for &'p mut PlannedTilesMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'p,
    OuterL: Traverse + 'p,
    InnerL: Layout,
    OuterL::Shape: IndexOwned + Clone,
    Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    IndicesIter<OuterL::Shape>: Iterator<Item = <OuterL::Shape as IndexOwned>::OwnedIndex>,
    <OuterL::Shape as IndexOwned>::OwnedIndex:
        Borrow<OuterL::Index> + Borrow<<OuterL::Shape as IndexSpace>::Index>,
{
    type Item = ArrayViewMut<'p, C, PlannedLayout<'p, InnerL>>;
    type Shape = OuterL::Shape;
    type Ord = PlannedTilesOrdIterMut<'p, 'a, C, OuterL, InnerL>;
    type Unord = PlannedTilesUnordIterMut<'p, 'a, C, OuterL, InnerL>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        PlannedTilesOrdIterMut { tiles: self, order }
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        PlannedTilesUnordIterMut { tiles: self }
    }
}
