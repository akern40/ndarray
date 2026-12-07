use core::fmt;
use core::iter::FusedIterator;
use core::marker::PhantomData;
use core::mem;

use nd_layout::{AxisChunkPlan, IndexAxis, Layout, Shape};
use nd_storage::{Cursor, CursorMut};

use crate::{ArrayRef, ArrayView, ArrayViewMut};

enum TileState<OuterL: Layout> {
    Fresh(OuterL),
    Iterating(OuterL::IntoOffsets),
    Done,
}

impl<OuterL: Layout> TileState<OuterL> {
    #[inline]
    fn next_offset(&mut self) -> Option<isize> {
        match self {
            Self::Fresh(_) => {
                let Self::Fresh(outer) = mem::replace(self, Self::Done) else {
                    unreachable!()
                };
                let mut offsets = outer.into_offsets();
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
    pub(crate) fn new(array: &'a ArrayRef<C, L>, axis: usize) -> Option<Self> {
        let len = array.layout().shape().axis_len(axis)?;
        Some(Self {
            cursor: array.cursor(),
            layout: array.layout(),
            axis,
            front: 0,
            back: len,
        })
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
    pub(crate) fn new(array: &'a mut ArrayRef<C, L>, axis: usize) -> Option<Self> {
        if !array.layout().is_unique() {
            return None;
        }
        let len = array.layout().shape().axis_len(axis)?;
        let cursor = array.cursor();
        let layout = array.layout();
        Some(Self {
            cursor,
            layout,
            axis,
            front: 0,
            back: len,
            _marker: PhantomData,
        })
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

pub struct TileIter<'a, C: Cursor, OuterL: Layout, InnerL: Layout> {
    cursor: C,
    outer: TileState<OuterL>,
    inner: InnerL,
    remaining: Option<usize>,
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
    pub(crate) fn new(cursor: C, outer: OuterL, inner: InnerL) -> Self {
        let remaining = outer.shape().size();
        Self {
            cursor,
            outer: TileState::Fresh(outer),
            inner,
            remaining,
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
        let offset = self.outer.next_offset()?;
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
        match self.outer {
            TileState::Fresh(outer) => {
                outer.fold_ordered_runs(init, |mut acc, start_offset, run_len, stride| {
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

pub struct TileIterMut<'a, C: CursorMut, OuterL: Layout, InnerL: Layout> {
    cursor: C,
    outer: TileState<OuterL>,
    inner: InnerL,
    remaining: Option<usize>,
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
    pub(crate) unsafe fn new(cursor: C, outer: OuterL, inner: InnerL) -> Self {
        let remaining = outer.shape().size();
        Self {
            cursor,
            outer: TileState::Fresh(outer),
            inner,
            remaining,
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
        let offset = self.outer.next_offset()?;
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
        match self.outer {
            TileState::Fresh(outer) => {
                outer.fold_ordered_runs(init, |mut acc, start_offset, run_len, stride| {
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

impl<C: CursorMut, OuterL: Layout, InnerL: Layout> WindowsMut<'_, C, OuterL, InnerL> {
    #[inline]
    pub(crate) unsafe fn new(cursor: C, outer: OuterL, inner: InnerL) -> Self {
        let remaining = outer.shape().size();
        Self {
            cursor,
            outer: TileState::Fresh(outer),
            inner,
            remaining,
            _marker: PhantomData,
        }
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
        let offset = self.outer.next_offset()?;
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
        match mem::replace(&mut self.outer, TileState::Done) {
            TileState::Fresh(outer) => {
                outer.fold_ordered_runs((), |(), start_offset, run_len, stride| {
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

#[cfg(kani)]
mod kani_proofs {
    use nd_layout::LaneLayout;

    use crate::ArrayViewMut;

    #[kani::proof]
    #[kani::unwind(4)]
    fn try_iter_mut_stays_in_bounds() {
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

        if let Some(iter) = view.try_iter_mut() {
            let mut count = 0_usize;
            for elem in iter {
                *elem = elem.wrapping_add(1);
                count += 1;
            }
            assert_eq!(count, len);
        }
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

        if let Some(mut lanes) = view.lanes_mut(0)
            && let Some(mut lane) = lanes.next()
            && let Some(iter) = lane.try_iter_mut()
        {
            for elem in iter {
                *elem = elem.wrapping_add(1);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn windows_mut_and_axis_chunks_mut_stay_in_bounds() {
        use nd_layout::{AffinePlan, AxisChunkPlan, Layout};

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
        if !view.layout().is_unique() {
            return;
        }
        let cursor = view.cursor();
        let plan = AxisChunkPlan::new(1, layout, 0, None);
        let chunks = unsafe { crate::AxisChunksIterMut::new(cursor, plan) };
        chunks.fold((), |(), mut chunk| {
            if let Some(cell) = chunk.get_mut(&[0]) {
                *cell = cell.wrapping_add(1);
            }
        });

        let Some(outer) = AffinePlan::try_from_axes(0, &[]) else {
            return;
        };
        let mut windows = unsafe { crate::WindowsMut::new(cursor, outer, layout) };
        windows.for_each(|mut win| {
            if let Some(cell) = win.get_mut(&[0]) {
                *cell = cell.wrapping_add(1);
            }
        });
    }
}
