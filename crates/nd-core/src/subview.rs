use core::fmt;
use core::iter::FusedIterator;
use core::mem;

use nd_layout::{
    AxisChunkPlan, AxisChunks, AxisStrides, AxisWindows, Extent, InBounds, IndexAxis, Indices,
    IterInOrder, Lanes, Layout, Offsets, Order, Shape, SplitAt, StepAxis, TilePlan, Traverse,
    fold_disjoint_runs, fold_runs,
};
use nd_storage::{Cursor, CursorMut};

use crate::placed::{Exclusive, Placed, Shared, split_outer, step_outer};
use crate::{ArrayRef, ArrayView, ArrayViewMut, Indexed, Pair};

enum TileState<OuterL: Layout> {
    Fresh(OuterL),
    Iterating(Offsets<OuterL>),
    Done,
}

impl<OuterL: Layout> TileState<OuterL> {
    #[inline]
    fn next_offset(&mut self, order: Order) -> Option<isize>
    where
        OuterL: Traverse,
    {
        match self {
            Self::Fresh(_) => {
                let Self::Fresh(outer) = mem::replace(self, Self::Done) else {
                    unreachable!()
                };
                let mut offsets = Offsets::new(outer, order);
                let next = offsets.next();
                if next.is_some() {
                    *self = Self::Iterating(offsets);
                }
                next
            }
            Self::Iterating(offsets) => {
                let next = offsets.next();
                if next.is_none() {
                    *self = Self::Done;
                }
                next
            }
            Self::Done => None,
        }
    }
}

pub struct AxisView<'a, C: Cursor, L: Layout> {
    array: &'a ArrayRef<C, L>,
    axis: usize,
    len: usize,
}

impl<C: Cursor, L: Layout> Clone for AxisView<'_, C, L> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: Cursor, L: Layout> Copy for AxisView<'_, C, L> {}

impl<'a, C: Cursor, L: Layout> AxisView<'a, C, L> {
    #[inline]
    pub(crate) fn new(array: &'a ArrayRef<C, L>, axis: usize) -> Option<Self> {
        let len = array.layout().shape().axis_len(axis)?;
        Some(Self { array, axis, len })
    }

    #[inline]
    pub const fn axis(&self) -> usize {
        self.axis
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn iter(self) -> AxisIter<'a, C, L>
    where
        L: IndexAxis + Clone,
        L::Indexed: Clone,
    {
        AxisIter::new_with_len(self.array, self.axis, self.len)
    }

    #[inline]
    pub fn try_lanes(self) -> Option<Tiles<'a, C, L::Outer, L::Lane>>
    where
        L: Lanes,
    {
        let plan = self
            .array
            .shared_plan(|array| array.lanes_plan(self.axis))?;
        Some(Tiles::new(plan))
    }

    #[inline]
    #[track_caller]
    pub fn lanes(self) -> Tiles<'a, C, L::Outer, L::Lane>
    where
        L: Lanes,
    {
        let axis = self.axis;
        let ndim = self.array.layout().ndim();
        let Some(tiles) = self.try_lanes() else {
            panic_lanes_unavailable(axis, ndim);
        };
        tiles
    }

    #[inline]
    pub fn try_chunks(self, chunk_size: usize) -> Option<AxisChunksIter<'a, C, L>>
    where
        L: AxisChunks,
    {
        let plan = self
            .array
            .shared_plan(|array| array.axis_chunks_plan(self.axis, chunk_size))?;
        Some(AxisChunksIter::new(plan))
    }

    #[inline]
    #[track_caller]
    pub fn chunks(self, chunk_size: usize) -> AxisChunksIter<'a, C, L>
    where
        L: AxisChunks,
    {
        let axis = self.axis;
        let len = self.len;
        let Some(iter) = self.try_chunks(chunk_size) else {
            panic_invalid_axis_size("chunks", chunk_size, axis, len);
        };
        iter
    }

    #[inline]
    pub fn try_windows(self, window_size: usize) -> Option<Tiles<'a, C, L::Outer, L::Window>>
    where
        L: AxisWindows,
    {
        let plan = self
            .array
            .shared_plan(|array| array.axis_windows_plan(self.axis, window_size))?;
        Some(Tiles::new(plan))
    }

    #[inline]
    #[track_caller]
    pub fn windows(self, window_size: usize) -> Tiles<'a, C, L::Outer, L::Window>
    where
        L: AxisWindows,
    {
        let axis = self.axis;
        let len = self.len;
        let Some(tiles) = self.try_windows(window_size) else {
            panic_invalid_axis_size("windows", window_size, axis, len);
        };
        tiles
    }
}

impl<C: Cursor, L: Layout> fmt::Debug for AxisView<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AxisView")
            .field("axis", &self.axis)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

pub struct AxisViewMut<'a, C: CursorMut, L: Layout> {
    array: &'a mut ArrayRef<C, L>,
    axis: usize,
    len: usize,
}

impl<'a, C: CursorMut, L: Layout> AxisViewMut<'a, C, L> {
    #[inline]
    pub(crate) fn new(array: &'a mut ArrayRef<C, L>, axis: usize) -> Option<Self> {
        let len = array.layout().shape().axis_len(axis)?;
        Some(Self { array, axis, len })
    }

    #[inline]
    pub const fn axis(&self) -> usize {
        self.axis
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn iter(self) -> AxisIterMut<'a, C, L>
    where
        L: IndexAxis + Clone,
        L::Indexed: Clone,
    {
        AxisIterMut::new_with_len(self.array, self.axis, self.len)
    }

    #[inline]
    pub fn try_lanes(self) -> Option<TilesMut<'a, C, L::Outer, L::Lane>>
    where
        L: Lanes,
    {
        let axis = self.axis;
        let plan = self.array.exclusive_plan(|array| array.lanes_plan(axis))?;
        Some(TilesMut::new(plan))
    }

    #[inline]
    #[track_caller]
    pub fn lanes(self) -> TilesMut<'a, C, L::Outer, L::Lane>
    where
        L: Lanes,
    {
        let axis = self.axis;
        let ndim = self.array.layout().ndim();
        let Some(tiles) = self.try_lanes() else {
            panic_lanes_unavailable(axis, ndim);
        };
        tiles
    }

    #[inline]
    pub fn try_chunks(self, chunk_size: usize) -> Option<AxisChunksIterMut<'a, C, L>>
    where
        L: AxisChunks,
    {
        let axis = self.axis;
        let plan = self
            .array
            .exclusive_plan(|array| array.axis_chunks_plan(axis, chunk_size))?;
        Some(AxisChunksIterMut::new(plan))
    }

    #[inline]
    #[track_caller]
    pub fn chunks(self, chunk_size: usize) -> AxisChunksIterMut<'a, C, L>
    where
        L: AxisChunks,
    {
        let axis = self.axis;
        let len = self.len;
        let Some(iter) = self.try_chunks(chunk_size) else {
            panic_invalid_axis_size("chunks", chunk_size, axis, len);
        };
        iter
    }

    #[inline]
    pub fn try_windows(self, window_size: usize) -> Option<WindowsMut<'a, C, L::Outer, L::Window>>
    where
        L: AxisWindows,
    {
        let axis = self.axis;
        let plan = self
            .array
            .exclusive_plan(|array| array.axis_windows_plan(axis, window_size))?;
        Some(WindowsMut::new(plan, Order::RowMajor))
    }

    #[inline]
    #[track_caller]
    pub fn windows(self, window_size: usize) -> WindowsMut<'a, C, L::Outer, L::Window>
    where
        L: AxisWindows,
    {
        let axis = self.axis;
        let len = self.len;
        let Some(windows) = self.try_windows(window_size) else {
            panic_invalid_axis_size("windows", window_size, axis, len);
        };
        windows
    }
}

impl<C: CursorMut, L: Layout> fmt::Debug for AxisViewMut<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AxisViewMut")
            .field("axis", &self.axis)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

pub struct AxisIter<'a, C: Cursor, L: IndexAxis> {
    array: &'a ArrayRef<C, L>,
    axis: usize,
    front: usize,
    back: usize,
}

impl<'a, C: Cursor, L: IndexAxis> AxisIter<'a, C, L> {
    #[inline]
    pub(crate) const fn new_with_len(array: &'a ArrayRef<C, L>, axis: usize, len: usize) -> Self {
        Self {
            array,
            axis,
            front: 0,
            back: len,
        }
    }
}

impl<C: Cursor, L: IndexAxis> fmt::Debug for AxisIter<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AxisIter")
            .field("axis", &self.axis)
            .field("remaining", &self.back.saturating_sub(self.front))
            .finish_non_exhaustive()
    }
}

impl<'a, C: Cursor, L: IndexAxis + Clone> AxisIter<'a, C, L> {
    #[inline]
    fn view_at(&self, index: usize) -> Option<ArrayView<'a, C, L::Indexed>> {
        self.array
            .shared_plan(|array| array.as_ref().cloned().index_axis(self.axis, index))
            .map(ArrayView::from)
    }
}

impl<'a, C: Cursor, L: IndexAxis + Clone> Iterator for AxisIter<'a, C, L>
where
    L::Indexed: Clone,
{
    type Item = ArrayView<'a, C, L::Indexed>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let index = self.front;
        self.front += 1;
        self.view_at(index)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.back.saturating_sub(self.front);
        (remaining, Some(remaining))
    }

    #[inline]
    fn fold<B, F>(self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        if self.front >= self.back {
            return init;
        }
        let plan = self.array.shared_plan(|array| array.axis_plan(self.axis));
        if let Some(plan) = plan
            && let Ok(start) = isize::try_from(self.front)
        {
            let stride = plan.inner().outer().stride();
            let mut offset = start.wrapping_mul(stride);
            for _ in self.front..self.back {
                let Some(tile) = plan.tile_at(offset) else {
                    break;
                };
                init = f(init, ArrayView::from(tile));
                offset = offset.wrapping_add(stride);
            }
            return init;
        }
        for index in self.front..self.back {
            let Some(view) = self.view_at(index) else {
                break;
            };
            init = f(init, view);
        }
        init
    }
}

impl<C: Cursor, L: IndexAxis + Clone> DoubleEndedIterator for AxisIter<'_, C, L>
where
    L::Indexed: Clone,
{
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        self.view_at(self.back)
    }
}

impl<C: Cursor, L: IndexAxis + Clone> ExactSizeIterator for AxisIter<'_, C, L> where
    L::Indexed: Clone
{
}

impl<C: Cursor, L: IndexAxis + Clone> FusedIterator for AxisIter<'_, C, L> where L::Indexed: Clone {}

pub struct AxisIterMut<'a, C: CursorMut, L: IndexAxis> {
    array: Exclusive<'a, C, &'a L>,
    axis: usize,
    front: usize,
    back: usize,
}

impl<'a, C: CursorMut, L: IndexAxis> AxisIterMut<'a, C, L> {
    #[inline]
    pub(crate) const fn new_with_len(
        array: &'a mut ArrayRef<C, L>,
        axis: usize,
        len: usize,
    ) -> Self {
        Self {
            array: array.exclusive_layout(),
            axis,
            front: 0,
            back: len,
        }
    }
}

impl<'a, C: CursorMut, L: IndexAxis + Clone> AxisIterMut<'a, C, L> {
    #[inline]
    fn view_at(&self, index: usize) -> Option<ArrayViewMut<'a, C, L::Indexed>> {
        let part = unsafe {
            self.array
                .part_unchecked(|array| array.cloned().index_axis(self.axis, index))
        };
        part.map(ArrayViewMut::from)
    }
}

impl<C: CursorMut, L: IndexAxis> fmt::Debug for AxisIterMut<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AxisIterMut")
            .field("axis", &self.axis)
            .field("remaining", &self.back.saturating_sub(self.front))
            .finish_non_exhaustive()
    }
}

impl<'a, C: CursorMut, L: IndexAxis + Clone> Iterator for AxisIterMut<'a, C, L>
where
    L::Indexed: Clone,
{
    type Item = ArrayViewMut<'a, C, L::Indexed>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let index = self.front;
        self.front += 1;
        self.view_at(index)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.back.saturating_sub(self.front);
        (remaining, Some(remaining))
    }

    #[inline]
    fn fold<B, F>(self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        if self.front >= self.back {
            return init;
        }
        let plan = unsafe {
            self.array
                .part_unchecked(|array| array.cloned().axis_plan(self.axis))
        };
        if let Some(plan) = plan
            && let Ok(start) = isize::try_from(self.front)
        {
            let stride = plan.inner().outer().stride();
            let mut offset = start.wrapping_mul(stride);
            for _ in self.front..self.back {
                let Some(tile) = (unsafe { plan.tile_unchecked(offset) }) else {
                    break;
                };
                init = f(init, ArrayViewMut::from(tile));
                offset = offset.wrapping_add(stride);
            }
            return init;
        }
        for index in self.front..self.back {
            let Some(view) = self.view_at(index) else {
                break;
            };
            init = f(init, view);
        }
        init
    }
}

impl<C: CursorMut, L: IndexAxis + Clone> DoubleEndedIterator for AxisIterMut<'_, C, L>
where
    L::Indexed: Clone,
{
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        self.view_at(self.back)
    }
}

impl<C: CursorMut, L: IndexAxis + Clone> ExactSizeIterator for AxisIterMut<'_, C, L> where
    L::Indexed: Clone
{
}

impl<C: CursorMut, L: IndexAxis + Clone> FusedIterator for AxisIterMut<'_, C, L> where
    L::Indexed: Clone
{
}

pub struct Tiles<'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    plan: Shared<'a, C, TilePlan<OuterL, InnerL>>,
}

impl<'a, C: Cursor, OuterL: Layout, InnerL: Layout> Tiles<'a, C, OuterL, InnerL> {
    #[inline]
    pub(crate) const fn new(plan: Shared<'a, C, TilePlan<OuterL, InnerL>>) -> Self {
        Self { plan }
    }

    #[inline]
    pub(crate) fn into_plan(self) -> Shared<'a, C, TilePlan<OuterL, InnerL>> {
        self.plan
    }

    #[inline]
    pub fn try_step_axis(
        self,
        axis: usize,
        step: isize,
    ) -> Option<Tiles<'a, C, OuterL::Stepped, InnerL>>
    where
        OuterL: StepAxis,
    {
        let plan = self
            .plan
            .narrow(|plan| plan.try_map_outer(|outer| outer.step_axis(axis, step)))?;
        Some(Tiles::new(plan))
    }

    #[inline]
    #[track_caller]
    pub fn step_axis(self, axis: usize, step: isize) -> Tiles<'a, C, OuterL::Stepped, InnerL>
    where
        OuterL: StepAxis,
    {
        let ndim = self.outer().ndim();
        let Some(tiles) = self.try_step_axis(axis, step) else {
            panic_invalid_axis_step(axis, step, ndim);
        };
        tiles
    }

    #[inline]
    pub fn try_step(self, steps: &[isize]) -> Option<Self>
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let plan = self.plan.narrow(|plan| step_outer(plan, steps))?;
        Some(Self::new(plan))
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn step(self, steps: &[isize]) -> Self
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let ndim = self.outer().ndim();
        let Some(tiles) = self.try_step(steps) else {
            panic_invalid_tile_steps(steps, ndim);
        };
        tiles
    }

    #[inline]
    pub fn shape(&self) -> &OuterL::Shape {
        self.outer().shape()
    }

    #[inline]
    pub const fn outer(&self) -> &OuterL {
        self.plan.inner().outer()
    }

    #[inline]
    pub fn axis_stride(&self, axis: usize) -> Option<isize>
    where
        OuterL: AxisStrides,
    {
        self.outer().axis_stride(axis)
    }

    #[inline]
    pub fn is_unique(&self) -> bool {
        self.outer().is_unique()
    }

    #[inline]
    pub fn into_raw_parts(self) -> (C, OuterL, InnerL) {
        let (origin, plan) = self.plan.into_placed().into_parts();
        let (outer, inner) = plan.into_parts();
        (origin.cursor(), outer, inner)
    }

    #[inline]
    pub const unsafe fn from_raw_parts(cursor: C, outer: OuterL, inner: InnerL) -> Self {
        let plan = TilePlan::new(outer, inner);
        let placed = unsafe { InBounds::new_unchecked(Placed::new(cursor), plan) };
        Self::new(unsafe { Shared::new(placed) })
    }

    #[inline]
    pub fn indexed(self, order: Order) -> Indexed<TileIter<'a, C, OuterL, InnerL>, OuterL::Shape>
    where
        OuterL::Shape: Clone,
        Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    {
        let indices = Indices::from(self.outer().shape().clone()).iter_in(order);
        Indexed::new(TileIter::new(self.plan, order), indices)
    }
}

impl<'a, C: Cursor, OuterL: SplitAt, InnerL: Layout + Clone> Tiles<'a, C, OuterL, InnerL> {
    #[inline]
    pub fn try_split_at(
        self,
        axis: usize,
        index: usize,
    ) -> Option<Pair<Tiles<'a, C, OuterL::Part, InnerL>>> {
        let (left, right) = self.plan.split(|plan| split_outer(plan, axis, index))?;
        Some((Tiles::new(left), Tiles::new(right)))
    }
}

impl<C: Cursor, OuterL: Layout, InnerL: Layout> fmt::Debug for Tiles<'_, C, OuterL, InnerL> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tiles").finish_non_exhaustive()
    }
}

impl<'a, C: Cursor, OuterL: Layout, InnerL: Layout + Clone> Tiles<'a, C, OuterL, InnerL> {
    #[inline]
    pub fn into_iter_in(self, order: Order) -> TileIter<'a, C, OuterL, InnerL> {
        TileIter::new(self.plan, order)
    }
}

pub struct TileIter<'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    tiles: Shared<'a, C, TilePlan<Option<Extent>, InnerL>>,
    outer: TileState<OuterL>,
    remaining: Option<usize>,
    order: Order,
}

impl<'a, C: Cursor, OuterL: Layout, InnerL: Layout> TileIter<'a, C, OuterL, InnerL> {
    #[inline]
    pub(crate) fn new(plan: Shared<'a, C, TilePlan<OuterL, InnerL>>, order: Order) -> Self {
        let (tiles, outer) = plan.into_spanned();
        let remaining = outer.shape().size();
        Self {
            tiles,
            outer: TileState::Fresh(outer),
            remaining,
            order,
        }
    }
}

impl<C: Cursor, OuterL: Layout, InnerL: Layout> fmt::Debug for TileIter<'_, C, OuterL, InnerL> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TileIter")
            .field("remaining", &self.remaining)
            .finish_non_exhaustive()
    }
}

impl<'a, C: Cursor, OuterL: Traverse, InnerL: Layout + Clone> Iterator
    for TileIter<'a, C, OuterL, InnerL>
{
    type Item = ArrayView<'a, C, InnerL>;

    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.outer.next_offset(self.order)?;
        if let Some(rem) = &mut self.remaining {
            *rem = rem.saturating_sub(1);
        }
        self.tiles.tile_at(offset).map(ArrayView::from)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.remaining.map_or((0, None), |rem| (rem, Some(rem)))
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let tiles = self.tiles;
        match self.outer {
            TileState::Fresh(outer) => fold_runs(&outer, Some(self.order), init, |acc, run| {
                run.offsets()
                    .fold(acc, |acc, offset| match tiles.tile_at(offset) {
                        Some(tile) => f(acc, ArrayView::from(tile)),
                        None => acc,
                    })
            }),
            TileState::Iterating(offsets) => {
                offsets.fold(init, |acc, offset| match tiles.tile_at(offset) {
                    Some(tile) => f(acc, ArrayView::from(tile)),
                    None => acc,
                })
            }
            TileState::Done => init,
        }
    }
}

impl<C: Cursor, OuterL: Traverse, InnerL: Layout + Clone> FusedIterator
    for TileIter<'_, C, OuterL, InnerL>
{
}

pub struct TilesMut<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    plan: Exclusive<'a, C, TilePlan<OuterL, InnerL>>,
}

impl<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> TilesMut<'a, C, OuterL, InnerL> {
    #[inline]
    pub(crate) const fn new(plan: Exclusive<'a, C, TilePlan<OuterL, InnerL>>) -> Self {
        Self { plan }
    }

    #[inline]
    pub(crate) fn into_plan(self) -> Exclusive<'a, C, TilePlan<OuterL, InnerL>> {
        self.plan
    }

    #[inline]
    pub fn try_step_axis(
        self,
        axis: usize,
        step: isize,
    ) -> Option<TilesMut<'a, C, OuterL::Stepped, InnerL>>
    where
        OuterL: StepAxis,
    {
        let plan = self
            .plan
            .narrow(|plan| plan.try_map_outer(|outer| outer.step_axis(axis, step)))?;
        Some(TilesMut::new(plan))
    }

    #[inline]
    #[track_caller]
    pub fn step_axis(self, axis: usize, step: isize) -> TilesMut<'a, C, OuterL::Stepped, InnerL>
    where
        OuterL: StepAxis,
    {
        let ndim = self.outer().ndim();
        let Some(tiles) = self.try_step_axis(axis, step) else {
            panic_invalid_axis_step(axis, step, ndim);
        };
        tiles
    }

    #[inline]
    pub fn try_step(self, steps: &[isize]) -> Option<Self>
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let plan = self.plan.narrow(|plan| step_outer(plan, steps))?;
        Some(Self::new(plan))
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn step(self, steps: &[isize]) -> Self
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let ndim = self.outer().ndim();
        let Some(tiles) = self.try_step(steps) else {
            panic_invalid_tile_steps(steps, ndim);
        };
        tiles
    }

    #[inline]
    pub fn shape(&self) -> &OuterL::Shape {
        self.outer().shape()
    }

    #[inline]
    pub const fn outer(&self) -> &OuterL {
        self.plan.inner().outer()
    }

    #[inline]
    pub fn axis_stride(&self, axis: usize) -> Option<isize>
    where
        OuterL: AxisStrides,
    {
        self.outer().axis_stride(axis)
    }

    #[inline]
    pub fn is_unique(&self) -> bool {
        self.outer().is_unique()
    }

    #[inline]
    pub fn into_raw_parts(self) -> (C, OuterL, InnerL) {
        let (origin, plan) = self.plan.into_placed().into_parts();
        let (outer, inner) = plan.into_parts();
        (origin.cursor(), outer, inner)
    }

    #[inline]
    pub const unsafe fn from_raw_parts(cursor: C, outer: OuterL, inner: InnerL) -> Self {
        let plan = TilePlan::new(outer, inner);
        let placed = unsafe { InBounds::new_unchecked(Placed::new(cursor), plan) };
        Self::new(unsafe { Exclusive::new(placed) })
    }

    #[inline]
    pub fn indexed(self, order: Order) -> Indexed<TileIterMut<'a, C, OuterL, InnerL>, OuterL::Shape>
    where
        OuterL::Shape: Clone,
        Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    {
        let indices = Indices::from(self.outer().shape().clone()).iter_in(order);
        Indexed::new(TileIterMut::new(self.plan, order), indices)
    }
}

impl<'a, C: CursorMut, OuterL: SplitAt, InnerL: Layout + Clone> TilesMut<'a, C, OuterL, InnerL> {
    #[inline]
    pub fn try_split_at(
        self,
        axis: usize,
        index: usize,
    ) -> Option<Pair<TilesMut<'a, C, OuterL::Part, InnerL>>> {
        let (left, right) = unsafe {
            self.plan
                .split_unchecked(|plan| split_outer(plan, axis, index))
        }?;
        Some((TilesMut::new(left), TilesMut::new(right)))
    }
}

impl<C: CursorMut, OuterL: Layout, InnerL: Layout> fmt::Debug for TilesMut<'_, C, OuterL, InnerL> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TilesMut").finish_non_exhaustive()
    }
}

impl<'a, C: CursorMut, OuterL: Layout, InnerL: Layout + Clone> TilesMut<'a, C, OuterL, InnerL> {
    #[inline]
    pub fn into_iter_in(self, order: Order) -> TileIterMut<'a, C, OuterL, InnerL> {
        TileIterMut::new(self.plan, order)
    }
}

pub struct TileIterMut<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    tiles: Exclusive<'a, C, TilePlan<Option<Extent>, InnerL>>,
    outer: TileState<OuterL>,
    remaining: Option<usize>,
    order: Order,
}

impl<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> TileIterMut<'a, C, OuterL, InnerL> {
    #[inline]
    pub(crate) fn new(plan: Exclusive<'a, C, TilePlan<OuterL, InnerL>>, order: Order) -> Self {
        let (tiles, outer) = plan.into_spanned();
        let remaining = outer.shape().size();
        Self {
            tiles,
            outer: TileState::Fresh(outer),
            remaining,
            order,
        }
    }
}

impl<C: CursorMut, OuterL: Layout, InnerL: Layout> fmt::Debug
    for TileIterMut<'_, C, OuterL, InnerL>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TileIterMut")
            .field("remaining", &self.remaining)
            .finish_non_exhaustive()
    }
}

impl<'a, C: CursorMut, OuterL: Traverse, InnerL: Layout + Clone> Iterator
    for TileIterMut<'a, C, OuterL, InnerL>
{
    type Item = ArrayViewMut<'a, C, InnerL>;

    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.outer.next_offset(self.order)?;
        if let Some(rem) = &mut self.remaining {
            *rem = rem.saturating_sub(1);
        }
        let tile = unsafe { self.tiles.tile_unchecked(offset) };
        tile.map(ArrayViewMut::from)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.remaining.map_or((0, None), |rem| (rem, Some(rem)))
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let tiles = self.tiles;
        match self.outer {
            TileState::Fresh(outer) => {
                fold_disjoint_runs(&outer, Some(self.order), init, |acc, run| {
                    run.offsets().fold(acc, |acc, offset| {
                        match unsafe { tiles.tile_unchecked(offset) } {
                            Some(tile) => f(acc, ArrayViewMut::from(tile)),
                            None => acc,
                        }
                    })
                })
            }
            TileState::Iterating(offsets) => offsets.fold(init, |acc, offset| {
                match unsafe { tiles.tile_unchecked(offset) } {
                    Some(tile) => f(acc, ArrayViewMut::from(tile)),
                    None => acc,
                }
            }),
            TileState::Done => init,
        }
    }
}

impl<C: CursorMut, OuterL: Traverse, InnerL: Layout + Clone> FusedIterator
    for TileIterMut<'_, C, OuterL, InnerL>
{
}

pub struct WindowsMut<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    tiles: Exclusive<'a, C, TilePlan<Option<Extent>, InnerL>>,
    outer: TileState<OuterL>,
    remaining: Option<usize>,
    order: Order,
}

impl<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> WindowsMut<'a, C, OuterL, InnerL> {
    #[inline]
    pub(crate) fn new(plan: Exclusive<'a, C, TilePlan<OuterL, InnerL>>, order: Order) -> Self {
        let (tiles, outer) = plan.into_spanned();
        let remaining = outer.shape().size();
        Self {
            tiles,
            outer: TileState::Fresh(outer),
            remaining,
            order,
        }
    }

    #[inline]
    fn into_fresh(self) -> Option<Exclusive<'a, C, TilePlan<OuterL, InnerL>>> {
        let TileState::Fresh(outer) = self.outer else {
            return None;
        };
        unsafe { self.tiles.with_outer(outer) }
    }

    #[inline]
    pub fn try_step_axis(
        self,
        axis: usize,
        step: isize,
    ) -> Option<WindowsMut<'a, C, OuterL::Stepped, InnerL>>
    where
        OuterL: StepAxis,
    {
        let order = self.order;
        let plan = self
            .into_fresh()?
            .narrow(|plan| plan.try_map_outer(|outer| outer.step_axis(axis, step)))?;
        Some(WindowsMut::new(plan, order))
    }

    #[inline]
    #[track_caller]
    pub fn step_axis(self, axis: usize, step: isize) -> WindowsMut<'a, C, OuterL::Stepped, InnerL>
    where
        OuterL: StepAxis,
    {
        let TileState::Fresh(outer) = &self.outer else {
            panic_windows_mut_consumed("step_axis");
        };
        let ndim = outer.ndim();
        let Some(windows) = self.try_step_axis(axis, step) else {
            panic_invalid_axis_step(axis, step, ndim);
        };
        windows
    }

    #[inline]
    pub fn try_step(self, steps: &[isize]) -> Option<Self>
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let order = self.order;
        let plan = self.into_fresh()?.narrow(|plan| step_outer(plan, steps))?;
        Some(Self::new(plan, order))
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn step(self, steps: &[isize]) -> Self
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let TileState::Fresh(outer) = &self.outer else {
            panic_windows_mut_consumed("step");
        };
        let ndim = outer.ndim();
        let Some(windows) = self.try_step(steps) else {
            panic_invalid_tile_steps(steps, ndim);
        };
        windows
    }

    pub const fn remaining(&self) -> Option<usize> {
        self.remaining
    }

    pub fn next_window(&mut self) -> Option<ArrayViewMut<'_, C, InnerL>>
    where
        InnerL: Clone,
        OuterL: Traverse,
    {
        let offset = self.outer.next_offset(self.order)?;
        if let Some(rem) = &mut self.remaining {
            *rem = rem.saturating_sub(1);
        }
        let tile = unsafe { self.tiles.tile_unchecked(offset) };
        tile.map(ArrayViewMut::from)
    }

    #[inline]
    pub fn for_each<F>(&mut self, mut f: F)
    where
        InnerL: Clone,
        F: FnMut(ArrayViewMut<'_, C, InnerL>),
        OuterL: Traverse,
    {
        let tiles = &self.tiles;
        let mut visit = |offset| {
            if let Some(tile) = unsafe { tiles.tile_unchecked(offset) } {
                f(ArrayViewMut::from(tile));
            }
        };
        match mem::replace(&mut self.outer, TileState::Done) {
            TileState::Fresh(outer) => {
                fold_disjoint_runs(&outer, Some(self.order), (), |(), run| {
                    run.offsets().for_each(&mut visit);
                });
            }
            TileState::Iterating(offsets) => offsets.for_each(visit),
            TileState::Done => {}
        }
        self.remaining = Some(0);
    }
}

impl<C: CursorMut, OuterL: Layout, InnerL: Layout> fmt::Debug
    for WindowsMut<'_, C, OuterL, InnerL>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WindowsMut")
            .field("remaining", &self.remaining)
            .finish_non_exhaustive()
    }
}

pub struct AxisChunksIter<'a, C: Cursor, L: Layout> {
    plan: Shared<'a, C, AxisChunkPlan<L>>,
    front: usize,
    back: usize,
}

impl<'a, C: Cursor, L: Layout> AxisChunksIter<'a, C, L> {
    pub(crate) const fn new(plan: Shared<'a, C, AxisChunkPlan<L>>) -> Self {
        let back = plan.inner().len();
        Self {
            plan,
            front: 0,
            back,
        }
    }

    #[inline]
    fn view_at(&self, index: usize) -> Option<ArrayView<'a, C, L>>
    where
        L: Clone,
    {
        let chunk = self.plan.chunk_at(index)?;
        Some(ArrayView::from(chunk))
    }
}

impl<C: Cursor, L: Layout> fmt::Debug for AxisChunksIter<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AxisChunksIter")
            .field("remaining", &self.back.saturating_sub(self.front))
            .finish_non_exhaustive()
    }
}

impl<'a, C: Cursor, L: Layout + Clone> Iterator for AxisChunksIter<'a, C, L> {
    type Item = ArrayView<'a, C, L>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let index = self.front;
        self.front += 1;
        self.view_at(index)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.back.saturating_sub(self.front);
        (remaining, Some(remaining))
    }

    fn fold<B, F>(self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        for index in self.front..self.back {
            let Some(view) = self.view_at(index) else {
                break;
            };
            init = f(init, view);
        }
        init
    }
}

impl<C: Cursor, L: Layout + Clone> DoubleEndedIterator for AxisChunksIter<'_, C, L> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        self.view_at(self.back)
    }
}

impl<C: Cursor, L: Layout + Clone> ExactSizeIterator for AxisChunksIter<'_, C, L> {}

impl<C: Cursor, L: Layout + Clone> FusedIterator for AxisChunksIter<'_, C, L> {}

pub struct AxisChunksIterMut<'a, C: CursorMut, L: Layout> {
    plan: Exclusive<'a, C, AxisChunkPlan<L>>,
    front: usize,
    back: usize,
}

impl<'a, C: CursorMut, L: Layout> AxisChunksIterMut<'a, C, L> {
    pub(crate) const fn new(plan: Exclusive<'a, C, AxisChunkPlan<L>>) -> Self {
        let back = plan.inner().len();
        Self {
            plan,
            front: 0,
            back,
        }
    }

    #[inline]
    fn view_at(&self, index: usize) -> Option<ArrayViewMut<'a, C, L>>
    where
        L: Clone,
    {
        let chunk = unsafe { self.plan.chunk_unchecked(index) }?;
        Some(ArrayViewMut::from(chunk))
    }
}

impl<C: CursorMut, L: Layout> fmt::Debug for AxisChunksIterMut<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AxisChunksIterMut")
            .field("remaining", &self.back.saturating_sub(self.front))
            .finish_non_exhaustive()
    }
}

impl<'a, C: CursorMut, L: Layout + Clone> Iterator for AxisChunksIterMut<'a, C, L> {
    type Item = ArrayViewMut<'a, C, L>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let index = self.front;
        self.front += 1;
        self.view_at(index)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.back.saturating_sub(self.front);
        (remaining, Some(remaining))
    }

    fn fold<B, F>(self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        for index in self.front..self.back {
            let Some(view) = self.view_at(index) else {
                break;
            };
            init = f(init, view);
        }
        init
    }
}

impl<C: CursorMut, L: Layout + Clone> DoubleEndedIterator for AxisChunksIterMut<'_, C, L> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        self.view_at(self.back)
    }
}

impl<C: CursorMut, L: Layout + Clone> ExactSizeIterator for AxisChunksIterMut<'_, C, L> {}

impl<C: CursorMut, L: Layout + Clone> FusedIterator for AxisChunksIterMut<'_, C, L> {}

#[cold]
#[inline(never)]
#[track_caller]
#[expect(clippy::panic, reason = "panicking shorthand helper")]
fn panic_lanes_unavailable(axis: usize, ndim: usize) -> ! {
    panic!("lanes plan unavailable for axis {axis} of array with rank {ndim}");
}

#[cold]
#[inline(never)]
#[track_caller]
#[expect(clippy::panic, reason = "panicking shorthand helper")]
fn panic_invalid_axis_size(op: &str, size: usize, axis: usize, axis_len: usize) -> ! {
    panic!("invalid {op} size {size} for axis {axis} of length {axis_len}");
}

#[cold]
#[inline(never)]
#[track_caller]
#[expect(clippy::panic, reason = "panicking shorthand helper")]
fn panic_invalid_axis_step(axis: usize, step: isize, ndim: usize) -> ! {
    panic!("invalid step {step} for axis {axis} of tile grid with rank {ndim}");
}

#[cold]
#[inline(never)]
#[track_caller]
#[expect(clippy::panic, reason = "panicking shorthand helper")]
fn panic_invalid_tile_steps(steps: &[isize], ndim: usize) -> ! {
    panic!("invalid tile steps {steps:?} for tile grid of rank {ndim}");
}

#[cold]
#[inline(never)]
#[track_caller]
#[expect(clippy::panic, reason = "panicking shorthand helper")]
fn panic_windows_mut_consumed(op: &str) -> ! {
    panic!("cannot call {op} on WindowsMut after iteration has started");
}

#[cfg(kani)]
mod kani_proofs {
    use nd_layout::{LaneLayout, Order};

    use crate::ArrayViewMut;

    #[kani::proof]
    #[kani::unwind(4)]
    fn iter_mut_stays_in_bounds() {
        let mut buf = [0_u8; 3];
        let len: usize = kani::any();
        let stride: isize = kani::any();
        let zero: usize = kani::any();
        kani::assume(len <= 3);
        kani::assume((-2..=2).contains(&stride));
        kani::assume(zero <= 3);

        let Some(layout) = LaneLayout::try_new(len, stride) else {
            return;
        };
        let Some(mut view) = ArrayViewMut::try_from_slice(&mut buf, layout, zero) else {
            return;
        };

        let mut count = 0_usize;
        for elem in view.iter_ord_mut(Order::RowMajor) {
            *elem = elem.wrapping_add(1);
            count += 1;
        }
        assert_eq!(count, len);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn lanes_mut_stays_in_bounds() {
        let mut buf = [0_u8; 3];
        let len: usize = kani::any();
        let stride: isize = kani::any();
        let zero: usize = kani::any();
        kani::assume(len <= 3);
        kani::assume((-2..=2).contains(&stride));
        kani::assume(zero <= 3);

        let Some(layout) = LaneLayout::try_new(len, stride) else {
            return;
        };
        let Some(mut view) = ArrayViewMut::try_from_slice(&mut buf, layout, zero) else {
            return;
        };

        if let Some(axis_mut) = view.try_axis_mut(0)
            && let Some(lanes) = axis_mut.try_lanes()
            && let Some(mut lane) = lanes.into_iter_in(Order::RowMajor).next()
        {
            for elem in lane.iter_ord_mut(Order::RowMajor) {
                *elem = elem.wrapping_add(1);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn windows_mut_and_axis_chunks_mut_stay_in_bounds() {
        use nd_layout::AxisChunkPlan;

        let mut buf = [0_u8; 3];
        let len: usize = kani::any();
        let stride: isize = kani::any();
        let zero: usize = kani::any();
        kani::assume((1..=3).contains(&len));
        kani::assume((-2..=2).contains(&stride));
        kani::assume(zero <= 3);

        let Some(layout) = LaneLayout::try_new(len, stride) else {
            return;
        };
        let Some(mut view) = ArrayViewMut::try_from_slice(&mut buf, layout, zero) else {
            return;
        };
        let plan = view
            .exclusive_plan(|array| {
                array.try_derive(|&layout| Some((AxisChunkPlan::new(1, layout, 0, None), 0)))
            })
            .expect("single chunk covers its parent");
        let chunks = crate::AxisChunksIterMut::new(plan);
        chunks.fold((), |(), mut chunk| {
            if let Some(cell) = chunk.get_mut(&[0]) {
                *cell = cell.wrapping_add(1);
            }
        });

        let step: isize = kani::any();
        kani::assume((-2..=2).contains(&step));
        if let Some(axis_mut) = view.try_axis_mut(0)
            && let Some(windows) = axis_mut.try_windows(1)
            && let Some(mut stepped) = windows.try_step(&[step])
        {
            stepped.for_each(|mut win| {
                if let Some(cell) = win.get_mut(&[0]) {
                    *cell = cell.wrapping_add(1);
                }
            });
        }
    }
}
