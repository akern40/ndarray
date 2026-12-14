use core::fmt;
use core::iter::FusedIterator;
use core::marker::PhantomData;
use core::mem;

use nd_layout::{
    AxisChunkPlan, AxisChunks, AxisWindows, IndexAxis, Indices, IterInOrder, Lanes, Layout, Order,
    Shape, StepAxis,
};
use nd_storage::{Cursor, CursorMut};

use crate::{ArrayRef, ArrayView, ArrayViewMut, Indexed};

enum TileState<OuterL: Layout> {
    Fresh(OuterL),
    Iterating(OuterL::IntoOffsets),
    Done,
}

impl<OuterL: Layout> TileState<OuterL> {
    #[inline]
    fn next_offset(&mut self, order: Order) -> Option<isize> {
        match self {
            Self::Fresh(_) => {
                let Self::Fresh(outer) = mem::replace(self, Self::Done) else {
                    unreachable!()
                };
                let mut offsets = outer.into_offsets(order);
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
    #[must_use]
    pub const fn axis(&self) -> usize {
        self.axis
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    #[must_use]
    pub fn iter(self) -> AxisIter<'a, C, L>
    where
        L: IndexAxis + Clone,
        L::Indexed: Clone,
    {
        AxisIter::new_with_len(self.array, self.axis, self.len)
    }

    #[inline]
    #[must_use]
    pub fn try_lanes(self) -> Option<Tiles<'a, C, L::Outer, L::Lane>>
    where
        L: Lanes,
    {
        let (outer, lane) = self.array.layout().lanes_plan(self.axis)?.into_parts();
        Some(Tiles::new(self.array.cursor(), outer, lane))
    }

    #[inline]
    #[track_caller]
    #[must_use]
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
    #[must_use]
    pub fn try_chunks(self, chunk_size: usize) -> Option<AxisChunksIter<'a, C, L>>
    where
        L: AxisChunks,
    {
        let plan = self
            .array
            .layout()
            .axis_chunks_plan(self.axis, chunk_size)?;
        Some(AxisChunksIter::new(self.array.cursor(), plan))
    }

    #[inline]
    #[track_caller]
    #[must_use]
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
    #[must_use]
    pub fn try_windows(self, window_size: usize) -> Option<Tiles<'a, C, L::Outer, L::Window>>
    where
        L: AxisWindows,
    {
        let (outer, inner) = self
            .array
            .layout()
            .axis_windows_plan(self.axis, window_size)?
            .into_parts();
        Some(Tiles::new(self.array.cursor(), outer, inner))
    }

    #[inline]
    #[track_caller]
    #[must_use]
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
    #[must_use]
    pub const fn axis(&self) -> usize {
        self.axis
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    #[must_use]
    pub fn iter(self) -> AxisIterMut<'a, C, L>
    where
        L: IndexAxis + Clone,
        L::Indexed: Clone,
    {
        AxisIterMut::new_with_len(self.array, self.axis, self.len)
    }

    #[inline]
    #[must_use]
    pub fn try_lanes(self) -> Option<TilesMut<'a, C, L::Outer, L::Lane>>
    where
        L: Lanes,
    {
        let (outer, lane) = self.array.layout().lanes_plan(self.axis)?.into_parts();
        Some(unsafe { TilesMut::new(self.array.cursor(), outer, lane) })
    }

    #[inline]
    #[track_caller]
    #[must_use]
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
    #[must_use]
    pub fn try_chunks(self, chunk_size: usize) -> Option<AxisChunksIterMut<'a, C, L>>
    where
        L: AxisChunks,
    {
        let plan = self
            .array
            .layout()
            .axis_chunks_plan(self.axis, chunk_size)?;
        Some(unsafe { AxisChunksIterMut::new(self.array.cursor(), plan) })
    }

    #[inline]
    #[track_caller]
    #[must_use]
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
    #[must_use]
    pub fn try_windows(self, window_size: usize) -> Option<WindowsMut<'a, C, L::Outer, L::Window>>
    where
        L: AxisWindows,
    {
        let (outer, inner) = self
            .array
            .layout()
            .axis_windows_plan(self.axis, window_size)?
            .into_parts();
        Some(unsafe { WindowsMut::new(self.array.cursor(), outer, inner, Order::RowMajor) })
    }

    #[inline]
    #[track_caller]
    #[must_use]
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
    cursor: C,
    layout: &'a L,
    axis: usize,
    front: usize,
    back: usize,
}

unsafe impl<C: Cursor, L: IndexAxis> Send for AxisIter<'_, C, L>
where
    C::Elem: Sync,
    L: Sync,
{
}

unsafe impl<C: Cursor, L: IndexAxis> Sync for AxisIter<'_, C, L>
where
    C::Elem: Sync,
    L: Sync,
{
}

impl<'a, C: Cursor, L: IndexAxis> AxisIter<'a, C, L> {
    #[inline]
    pub(crate) fn new_with_len(array: &'a ArrayRef<C, L>, axis: usize, len: usize) -> Self {
        Self {
            cursor: array.cursor(),
            layout: array.layout(),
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
        let (sub_layout, offset) = self.layout.clone().index_axis(self.axis, index)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayView::from_raw_parts(cursor, sub_layout) })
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
        if let Some((sub_layout, stride)) = self.layout.axis_uniform_step(self.axis)
            && let Ok(start_idx) = isize::try_from(self.front)
            && let Some(start_offset) = start_idx.checked_mul(stride)
        {
            let mut cursor = self.cursor;
            unsafe { cursor.advance(start_offset) };
            let count = self.back - self.front;
            for i in 0..count {
                let view = unsafe { ArrayView::from_raw_parts(cursor, sub_layout.clone()) };
                init = f(init, view);
                if i + 1 < count {
                    unsafe { cursor.advance(stride) };
                }
            }
            return init;
        }
        for index in self.front..self.back {
            let Some((sub_layout, offset)) = self.layout.clone().index_axis(self.axis, index)
            else {
                break;
            };
            let mut cursor = self.cursor;
            unsafe { cursor.advance(offset) };
            let view = unsafe { ArrayView::from_raw_parts(cursor, sub_layout) };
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
        let (sub_layout, offset) = self.layout.clone().index_axis(self.axis, self.back)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayView::from_raw_parts(cursor, sub_layout) })
    }
}

impl<C: Cursor, L: IndexAxis + Clone> ExactSizeIterator for AxisIter<'_, C, L> where
    L::Indexed: Clone
{
}

impl<C: Cursor, L: IndexAxis + Clone> FusedIterator for AxisIter<'_, C, L> where L::Indexed: Clone {}

pub struct AxisIterMut<'a, C: CursorMut, L: IndexAxis> {
    cursor: C,
    layout: &'a L,
    axis: usize,
    front: usize,
    back: usize,
    _marker: PhantomData<&'a mut C>,
}

unsafe impl<C: CursorMut, L: IndexAxis> Send for AxisIterMut<'_, C, L>
where
    C::Elem: Send,
    L: Sync,
{
}

unsafe impl<C: CursorMut, L: IndexAxis> Sync for AxisIterMut<'_, C, L>
where
    C::Elem: Sync,
    L: Sync,
{
}

impl<'a, C: CursorMut, L: IndexAxis> AxisIterMut<'a, C, L> {
    #[inline]
    pub(crate) fn new_with_len(array: &'a mut ArrayRef<C, L>, axis: usize, len: usize) -> Self {
        let cursor = array.cursor();
        let layout = array.layout();
        Self {
            cursor,
            layout,
            axis,
            front: 0,
            back: len,
            _marker: PhantomData,
        }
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
        let (sub_layout, offset) = self.layout.clone().index_axis(self.axis, index)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayViewMut::from_raw_parts(cursor, sub_layout) })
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
        if let Some((sub_layout, stride)) = self.layout.axis_uniform_step(self.axis)
            && let Ok(start_idx) = isize::try_from(self.front)
            && let Some(start_offset) = start_idx.checked_mul(stride)
        {
            let mut cursor = self.cursor;
            unsafe { cursor.advance(start_offset) };
            let count = self.back - self.front;
            for i in 0..count {
                let view = unsafe { ArrayViewMut::from_raw_parts(cursor, sub_layout.clone()) };
                init = f(init, view);
                if i + 1 < count {
                    unsafe { cursor.advance(stride) };
                }
            }
            return init;
        }
        for index in self.front..self.back {
            let Some((sub_layout, offset)) = self.layout.clone().index_axis(self.axis, index)
            else {
                break;
            };
            let mut cursor = self.cursor;
            unsafe { cursor.advance(offset) };
            let view = unsafe { ArrayViewMut::from_raw_parts(cursor, sub_layout) };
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
        let (sub_layout, offset) = self.layout.clone().index_axis(self.axis, self.back)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayViewMut::from_raw_parts(cursor, sub_layout) })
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

unsafe fn step_tile_outer<C: Cursor, OuterL: StepAxis<Stepped = OuterL>>(
    mut cursor: C,
    mut outer: OuterL,
    steps: &[isize],
) -> Option<(C, OuterL)> {
    if steps.len() != outer.ndim() {
        return None;
    }
    for (axis, &step) in steps.iter().enumerate() {
        let (stepped, translation) = outer.step_axis(axis, step)?;
        unsafe { cursor.advance(translation) };
        outer = stepped;
    }
    Some((cursor, outer))
}

pub struct Tiles<'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    cursor: C,
    outer: OuterL,
    inner: InnerL,
    _marker: PhantomData<&'a C>,
}

unsafe impl<C: Cursor, OuterL: Layout, InnerL: Layout> Send for Tiles<'_, C, OuterL, InnerL>
where
    C::Elem: Sync,
    OuterL: Send,
    InnerL: Send,
{
}

unsafe impl<C: Cursor, OuterL: Layout, InnerL: Layout> Sync for Tiles<'_, C, OuterL, InnerL>
where
    C::Elem: Sync,
    OuterL: Sync,
    InnerL: Sync,
{
}

impl<'a, C: Cursor, OuterL: Layout, InnerL: Layout> Tiles<'a, C, OuterL, InnerL> {
    #[inline]
    pub(crate) const fn new(cursor: C, outer: OuterL, inner: InnerL) -> Self {
        Self {
            cursor,
            outer,
            inner,
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub fn try_step_axis(
        self,
        axis: usize,
        step: isize,
    ) -> Option<Tiles<'a, C, OuterL::Stepped, InnerL>>
    where
        OuterL: StepAxis,
    {
        let (stepped, translation) = self.outer.step_axis(axis, step)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(translation) };
        Some(Tiles::new(cursor, stepped, self.inner))
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn step_axis(self, axis: usize, step: isize) -> Tiles<'a, C, OuterL::Stepped, InnerL>
    where
        OuterL: StepAxis,
    {
        let ndim = self.outer.ndim();
        let Some(tiles) = self.try_step_axis(axis, step) else {
            panic_invalid_axis_step(axis, step, ndim);
        };
        tiles
    }

    #[inline]
    #[must_use]
    pub fn try_step(self, steps: &[isize]) -> Option<Self>
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let (cursor, outer) = unsafe { step_tile_outer(self.cursor, self.outer, steps) }?;
        Some(Self::new(cursor, outer, self.inner))
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn step(self, steps: &[isize]) -> Self
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let ndim = self.outer.ndim();
        let Some(tiles) = self.try_step(steps) else {
            panic_invalid_tile_steps(steps, ndim);
        };
        tiles
    }

    #[inline]
    #[must_use]
    pub fn shape(&self) -> &OuterL::Shape {
        self.outer.shape()
    }

    #[inline]
    #[must_use]
    pub fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.outer.axis_stride(axis)
    }

    #[inline]
    #[must_use]
    pub fn is_unique(&self) -> bool {
        self.outer.is_unique()
    }

    #[inline]
    #[must_use]
    pub fn into_raw_parts(self) -> (C, OuterL, InnerL) {
        (self.cursor, self.outer, self.inner)
    }

    #[inline]
    #[must_use]
    pub const unsafe fn from_raw_parts(cursor: C, outer: OuterL, inner: InnerL) -> Self {
        Self::new(cursor, outer, inner)
    }

    #[inline]
    #[must_use]
    pub fn indexed(self, order: Order) -> Indexed<TileIter<'a, C, OuterL, InnerL>, OuterL::Shape>
    where
        OuterL::Shape: Clone,
        Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    {
        let indices = Indices::from(self.outer.shape().clone()).iter_in(order);
        Indexed::new(
            TileIter::new(self.cursor, self.outer, self.inner, order),
            indices,
        )
    }
}

impl<C: Cursor, OuterL: Layout, InnerL: Layout> fmt::Debug for Tiles<'_, C, OuterL, InnerL> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tiles").finish_non_exhaustive()
    }
}

impl<'a, C: Cursor, OuterL: Layout, InnerL: Layout + Clone> Tiles<'a, C, OuterL, InnerL> {
    #[inline]
    #[must_use]
    pub fn into_iter_in(self, order: Order) -> TileIter<'a, C, OuterL, InnerL> {
        TileIter::new(self.cursor, self.outer, self.inner, order)
    }
}

pub struct TileIter<'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    cursor: C,
    outer: TileState<OuterL>,
    inner: InnerL,
    remaining: Option<usize>,
    order: Order,
    _marker: PhantomData<&'a C>,
}

unsafe impl<C: Cursor, OuterL: Layout, InnerL: Layout> Send for TileIter<'_, C, OuterL, InnerL>
where
    C::Elem: Sync,
    OuterL: Send,
    OuterL::IntoOffsets: Send,
    InnerL: Send,
{
}

unsafe impl<C: Cursor, OuterL: Layout, InnerL: Layout> Sync for TileIter<'_, C, OuterL, InnerL>
where
    C::Elem: Sync,
    OuterL: Sync,
    OuterL::IntoOffsets: Sync,
    InnerL: Sync,
{
}

impl<C: Cursor, OuterL: Layout, InnerL: Layout> TileIter<'_, C, OuterL, InnerL> {
    #[inline]
    pub(crate) fn new(cursor: C, outer: OuterL, inner: InnerL, order: Order) -> Self {
        let remaining = outer.shape().size();
        Self {
            cursor,
            outer: TileState::Fresh(outer),
            inner,
            remaining,
            order,
            _marker: PhantomData,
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

impl<'a, C: Cursor, OuterL: Layout, InnerL: Layout + Clone> Iterator
    for TileIter<'a, C, OuterL, InnerL>
{
    type Item = ArrayView<'a, C, InnerL>;

    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.outer.next_offset(self.order)?;
        if let Some(rem) = &mut self.remaining {
            *rem = rem.saturating_sub(1);
        }
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayView::from_raw_parts(cursor, self.inner.clone()) })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.remaining.map_or((0, None), |rem| (rem, Some(rem)))
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let base = self.cursor;
        let inner = self.inner;
        let order = self.order;
        match self.outer {
            TileState::Fresh(outer) => {
                outer.fold_ordered_runs(order, init, |mut acc, start_offset, run_len, stride| {
                    let mut cursor = base;
                    unsafe { cursor.advance(start_offset) };
                    for i in 0..run_len {
                        let view = unsafe { ArrayView::from_raw_parts(cursor, inner.clone()) };
                        acc = f(acc, view);
                        if i + 1 < run_len {
                            unsafe { cursor.advance(stride) };
                        }
                    }
                    acc
                })
            }
            TileState::Iterating(offsets) => offsets.fold(init, |acc, offset| {
                let mut cursor = base;
                unsafe { cursor.advance(offset) };
                let view = unsafe { ArrayView::from_raw_parts(cursor, inner.clone()) };
                f(acc, view)
            }),
            TileState::Done => init,
        }
    }
}

impl<C: Cursor, OuterL: Layout, InnerL: Layout + Clone> FusedIterator
    for TileIter<'_, C, OuterL, InnerL>
{
}

pub struct TilesMut<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    cursor: C,
    outer: OuterL,
    inner: InnerL,
    _marker: PhantomData<&'a mut C>,
}

unsafe impl<C: CursorMut, OuterL: Layout, InnerL: Layout> Send for TilesMut<'_, C, OuterL, InnerL>
where
    C::Elem: Send,
    OuterL: Send,
    InnerL: Send,
{
}

unsafe impl<C: CursorMut, OuterL: Layout, InnerL: Layout> Sync for TilesMut<'_, C, OuterL, InnerL>
where
    C::Elem: Sync,
    OuterL: Sync,
    InnerL: Sync,
{
}

impl<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> TilesMut<'a, C, OuterL, InnerL> {
    #[inline]
    pub(crate) const unsafe fn new(cursor: C, outer: OuterL, inner: InnerL) -> Self {
        Self {
            cursor,
            outer,
            inner,
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub fn try_step_axis(
        self,
        axis: usize,
        step: isize,
    ) -> Option<TilesMut<'a, C, OuterL::Stepped, InnerL>>
    where
        OuterL: StepAxis,
    {
        let (stepped, translation) = self.outer.step_axis(axis, step)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(translation) };
        Some(unsafe { TilesMut::new(cursor, stepped, self.inner) })
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn step_axis(self, axis: usize, step: isize) -> TilesMut<'a, C, OuterL::Stepped, InnerL>
    where
        OuterL: StepAxis,
    {
        let ndim = self.outer.ndim();
        let Some(tiles) = self.try_step_axis(axis, step) else {
            panic_invalid_axis_step(axis, step, ndim);
        };
        tiles
    }

    #[inline]
    #[must_use]
    pub fn try_step(self, steps: &[isize]) -> Option<Self>
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let (cursor, outer) = unsafe { step_tile_outer(self.cursor, self.outer, steps) }?;
        Some(unsafe { Self::new(cursor, outer, self.inner) })
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn step(self, steps: &[isize]) -> Self
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let ndim = self.outer.ndim();
        let Some(tiles) = self.try_step(steps) else {
            panic_invalid_tile_steps(steps, ndim);
        };
        tiles
    }

    #[inline]
    #[must_use]
    pub fn shape(&self) -> &OuterL::Shape {
        self.outer.shape()
    }

    #[inline]
    #[must_use]
    pub fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.outer.axis_stride(axis)
    }

    #[inline]
    #[must_use]
    pub fn is_unique(&self) -> bool {
        self.outer.is_unique()
    }

    #[inline]
    #[must_use]
    pub fn into_raw_parts(self) -> (C, OuterL, InnerL) {
        (self.cursor, self.outer, self.inner)
    }

    #[inline]
    #[must_use]
    pub const unsafe fn from_raw_parts(cursor: C, outer: OuterL, inner: InnerL) -> Self {
        unsafe { Self::new(cursor, outer, inner) }
    }

    #[inline]
    #[must_use]
    pub fn indexed(self, order: Order) -> Indexed<TileIterMut<'a, C, OuterL, InnerL>, OuterL::Shape>
    where
        OuterL::Shape: Clone,
        Indices<OuterL::Shape>: From<OuterL::Shape> + IterInOrder<OuterL::Shape>,
    {
        let indices = Indices::from(self.outer.shape().clone()).iter_in(order);
        let iter = unsafe { TileIterMut::new(self.cursor, self.outer, self.inner, order) };
        Indexed::new(iter, indices)
    }
}

impl<C: CursorMut, OuterL: Layout, InnerL: Layout> fmt::Debug for TilesMut<'_, C, OuterL, InnerL> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TilesMut").finish_non_exhaustive()
    }
}

impl<'a, C: CursorMut, OuterL: Layout, InnerL: Layout + Clone> TilesMut<'a, C, OuterL, InnerL> {
    #[inline]
    #[must_use]
    pub fn into_iter_in(self, order: Order) -> TileIterMut<'a, C, OuterL, InnerL> {
        unsafe { TileIterMut::new(self.cursor, self.outer, self.inner, order) }
    }
}

pub struct TileIterMut<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    cursor: C,
    outer: TileState<OuterL>,
    inner: InnerL,
    remaining: Option<usize>,
    order: Order,
    _marker: PhantomData<&'a mut C>,
}

unsafe impl<C: CursorMut, OuterL: Layout, InnerL: Layout> Send
    for TileIterMut<'_, C, OuterL, InnerL>
where
    C::Elem: Send,
    OuterL: Send,
    OuterL::IntoOffsets: Send,
    InnerL: Send,
{
}

unsafe impl<C: CursorMut, OuterL: Layout, InnerL: Layout> Sync
    for TileIterMut<'_, C, OuterL, InnerL>
where
    C::Elem: Sync,
    OuterL: Sync,
    OuterL::IntoOffsets: Sync,
    InnerL: Sync,
{
}

impl<C: CursorMut, OuterL: Layout, InnerL: Layout> TileIterMut<'_, C, OuterL, InnerL> {
    #[inline]
    pub(crate) unsafe fn new(cursor: C, outer: OuterL, inner: InnerL, order: Order) -> Self {
        let remaining = outer.shape().size();
        Self {
            cursor,
            outer: TileState::Fresh(outer),
            inner,
            remaining,
            order,
            _marker: PhantomData,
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

impl<'a, C: CursorMut, OuterL: Layout, InnerL: Layout + Clone> Iterator
    for TileIterMut<'a, C, OuterL, InnerL>
{
    type Item = ArrayViewMut<'a, C, InnerL>;

    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.outer.next_offset(self.order)?;
        if let Some(rem) = &mut self.remaining {
            *rem = rem.saturating_sub(1);
        }
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayViewMut::from_raw_parts(cursor, self.inner.clone()) })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.remaining.map_or((0, None), |rem| (rem, Some(rem)))
    }

    #[inline]
    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        let base = self.cursor;
        let inner = self.inner;
        let order = self.order;
        match self.outer {
            TileState::Fresh(outer) => {
                outer.fold_ordered_runs(order, init, |mut acc, start_offset, run_len, stride| {
                    let mut cursor = base;
                    unsafe { cursor.advance(start_offset) };
                    for i in 0..run_len {
                        let view = unsafe { ArrayViewMut::from_raw_parts(cursor, inner.clone()) };
                        acc = f(acc, view);
                        if i + 1 < run_len {
                            unsafe { cursor.advance(stride) };
                        }
                    }
                    acc
                })
            }
            TileState::Iterating(offsets) => offsets.fold(init, |acc, offset| {
                let mut cursor = base;
                unsafe { cursor.advance(offset) };
                let view = unsafe { ArrayViewMut::from_raw_parts(cursor, inner.clone()) };
                f(acc, view)
            }),
            TileState::Done => init,
        }
    }
}

impl<C: CursorMut, OuterL: Layout, InnerL: Layout + Clone> FusedIterator
    for TileIterMut<'_, C, OuterL, InnerL>
{
}

pub struct WindowsMut<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    cursor: C,
    outer: TileState<OuterL>,
    inner: InnerL,
    remaining: Option<usize>,
    order: Order,
    _marker: PhantomData<&'a mut C>,
}

unsafe impl<C: CursorMut, OuterL: Layout, InnerL: Layout> Send for WindowsMut<'_, C, OuterL, InnerL>
where
    C::Elem: Send,
    OuterL: Send,
    OuterL::IntoOffsets: Send,
    InnerL: Send,
{
}

unsafe impl<C: CursorMut, OuterL: Layout, InnerL: Layout> Sync for WindowsMut<'_, C, OuterL, InnerL>
where
    C::Elem: Sync,
    OuterL: Sync,
    OuterL::IntoOffsets: Sync,
    InnerL: Sync,
{
}

impl<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> WindowsMut<'a, C, OuterL, InnerL> {
    #[inline]
    pub(crate) unsafe fn new(cursor: C, outer: OuterL, inner: InnerL, order: Order) -> Self {
        let remaining = outer.shape().size();
        Self {
            cursor,
            outer: TileState::Fresh(outer),
            inner,
            remaining,
            order,
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub fn try_step_axis(
        self,
        axis: usize,
        step: isize,
    ) -> Option<WindowsMut<'a, C, OuterL::Stepped, InnerL>>
    where
        OuterL: StepAxis,
    {
        let TileState::Fresh(outer) = self.outer else {
            return None;
        };
        let (stepped, translation) = outer.step_axis(axis, step)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(translation) };
        Some(unsafe { WindowsMut::new(cursor, stepped, self.inner, self.order) })
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn step_axis(self, axis: usize, step: isize) -> WindowsMut<'a, C, OuterL::Stepped, InnerL>
    where
        OuterL: StepAxis,
    {
        let TileState::Fresh(outer) = self.outer else {
            panic_windows_mut_consumed("step_axis");
        };
        let ndim = outer.ndim();
        let Some((stepped, translation)) = outer.step_axis(axis, step) else {
            panic_invalid_axis_step(axis, step, ndim);
        };
        let mut cursor = self.cursor;
        unsafe { cursor.advance(translation) };
        unsafe { WindowsMut::new(cursor, stepped, self.inner, self.order) }
    }

    #[inline]
    #[must_use]
    pub fn try_step(self, steps: &[isize]) -> Option<Self>
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let TileState::Fresh(outer) = self.outer else {
            return None;
        };
        let (cursor, outer) = unsafe { step_tile_outer(self.cursor, outer, steps) }?;
        Some(unsafe { Self::new(cursor, outer, self.inner, self.order) })
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn step(self, steps: &[isize]) -> Self
    where
        OuterL: StepAxis<Stepped = OuterL>,
    {
        let TileState::Fresh(outer) = self.outer else {
            panic_windows_mut_consumed("step");
        };
        let ndim = outer.ndim();
        let Some((cursor, outer)) = (unsafe { step_tile_outer(self.cursor, outer, steps) }) else {
            panic_invalid_tile_steps(steps, ndim);
        };
        unsafe { Self::new(cursor, outer, self.inner, self.order) }
    }

    #[must_use]
    pub const fn remaining(&self) -> Option<usize> {
        self.remaining
    }

    #[must_use]
    pub fn next_window(&mut self) -> Option<ArrayViewMut<'_, C, InnerL>>
    where
        InnerL: Clone,
    {
        let offset = self.outer.next_offset(self.order)?;
        if let Some(rem) = &mut self.remaining {
            *rem = rem.saturating_sub(1);
        }
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayViewMut::from_raw_parts(cursor, self.inner.clone()) })
    }

    #[inline]
    pub fn for_each<F>(&mut self, mut f: F)
    where
        InnerL: Clone,
        F: FnMut(ArrayViewMut<'_, C, InnerL>),
    {
        let base = self.cursor;
        let inner = &self.inner;
        let order = self.order;
        match mem::replace(&mut self.outer, TileState::Done) {
            TileState::Fresh(outer) => {
                outer.fold_ordered_runs(order, (), |(), start_offset, run_len, stride| {
                    let mut cursor = base;
                    unsafe { cursor.advance(start_offset) };
                    for i in 0..run_len {
                        let view = unsafe { ArrayViewMut::from_raw_parts(cursor, inner.clone()) };
                        f(view);
                        if i + 1 < run_len {
                            unsafe { cursor.advance(stride) };
                        }
                    }
                });
            }
            TileState::Iterating(offsets) => {
                offsets.fold((), |(), offset| {
                    let mut cursor = base;
                    unsafe { cursor.advance(offset) };
                    let view = unsafe { ArrayViewMut::from_raw_parts(cursor, inner.clone()) };
                    f(view);
                });
            }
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
    cursor: C,
    plan: AxisChunkPlan<L>,
    front: usize,
    back: usize,
    _marker: PhantomData<&'a C>,
}

unsafe impl<C: Cursor, L: Layout> Send for AxisChunksIter<'_, C, L>
where
    C::Elem: Sync,
    L: Send,
{
}

unsafe impl<C: Cursor, L: Layout> Sync for AxisChunksIter<'_, C, L>
where
    C::Elem: Sync,
    L: Sync,
{
}

impl<C: Cursor, L: Layout> AxisChunksIter<'_, C, L> {
    pub(crate) const fn new(cursor: C, plan: AxisChunkPlan<L>) -> Self {
        let back = plan.len();
        Self {
            cursor,
            plan,
            front: 0,
            back,
            _marker: PhantomData,
        }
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
        let (chunk_layout, offset) = self.plan.chunk_at(index)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayView::from_raw_parts(cursor, chunk_layout.clone()) })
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
            let Some((chunk_layout, offset)) = self.plan.chunk_at(index) else {
                break;
            };
            let mut cursor = self.cursor;
            unsafe { cursor.advance(offset) };
            let view = unsafe { ArrayView::from_raw_parts(cursor, chunk_layout.clone()) };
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
        let (chunk_layout, offset) = self.plan.chunk_at(self.back)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayView::from_raw_parts(cursor, chunk_layout.clone()) })
    }
}

impl<C: Cursor, L: Layout + Clone> ExactSizeIterator for AxisChunksIter<'_, C, L> {}

impl<C: Cursor, L: Layout + Clone> FusedIterator for AxisChunksIter<'_, C, L> {}

pub struct AxisChunksIterMut<'a, C: CursorMut, L: Layout> {
    cursor: C,
    plan: AxisChunkPlan<L>,
    front: usize,
    back: usize,
    _marker: PhantomData<&'a mut C>,
}

unsafe impl<C: CursorMut, L: Layout> Send for AxisChunksIterMut<'_, C, L>
where
    C::Elem: Send,
    L: Send,
{
}

unsafe impl<C: CursorMut, L: Layout> Sync for AxisChunksIterMut<'_, C, L>
where
    C::Elem: Sync,
    L: Sync,
{
}

impl<C: CursorMut, L: Layout> AxisChunksIterMut<'_, C, L> {
    pub(crate) const unsafe fn new(cursor: C, plan: AxisChunkPlan<L>) -> Self {
        let back = plan.len();
        Self {
            cursor,
            plan,
            front: 0,
            back,
            _marker: PhantomData,
        }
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
        let (chunk_layout, offset) = self.plan.chunk_at(index)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayViewMut::from_raw_parts(cursor, chunk_layout.clone()) })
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
            let Some((chunk_layout, offset)) = self.plan.chunk_at(index) else {
                break;
            };
            let mut cursor = self.cursor;
            unsafe { cursor.advance(offset) };
            let view = unsafe { ArrayViewMut::from_raw_parts(cursor, chunk_layout.clone()) };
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
        let (chunk_layout, offset) = self.plan.chunk_at(self.back)?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { ArrayViewMut::from_raw_parts(cursor, chunk_layout.clone()) })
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
    use nd_layout::LaneLayout;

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
        for elem in &mut view {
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
            && let Some(mut lane) = lanes.into_iter().next()
        {
            for elem in &mut lane {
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
        let cursor = view.cursor();
        let plan = AxisChunkPlan::new(1, layout, 0, None);
        let chunks = unsafe { crate::AxisChunksIterMut::new(cursor, plan) };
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
