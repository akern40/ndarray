use core::fmt;
use core::iter::FusedIterator;
use core::marker::PhantomData;

use nd_layout::{AffinePlan, IndexAxis, IntoAffinePlanOffsets, Layout, Shape};
use nd_storage::{Cursor, CursorMut};

use crate::{ArrayRef, ArrayView, ArrayViewMut};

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

impl<'a, C: Cursor, L: IndexAxis + Clone> Iterator for AxisIter<'a, C, L> {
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
}

impl<C: Cursor, L: IndexAxis + Clone> DoubleEndedIterator for AxisIter<'_, C, L> {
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

impl<C: Cursor, L: IndexAxis + Clone> ExactSizeIterator for AxisIter<'_, C, L> {}

impl<C: Cursor, L: IndexAxis + Clone> FusedIterator for AxisIter<'_, C, L> {}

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

impl<'a, C: CursorMut, L: IndexAxis + Clone> Iterator for AxisIterMut<'a, C, L> {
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
}

impl<C: CursorMut, L: IndexAxis + Clone> DoubleEndedIterator for AxisIterMut<'_, C, L> {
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

impl<C: CursorMut, L: IndexAxis + Clone> ExactSizeIterator for AxisIterMut<'_, C, L> {}

impl<C: CursorMut, L: IndexAxis + Clone> FusedIterator for AxisIterMut<'_, C, L> {}

pub struct TileIter<'a, C: Cursor, SubL: Layout> {
    cursor: C,
    offsets: IntoAffinePlanOffsets,
    inner: SubL,
    remaining: Option<usize>,
    _marker: PhantomData<&'a C>,
}

unsafe impl<C: Cursor, SubL: Layout> Send for TileIter<'_, C, SubL>
where
    C::Elem: Sync,
    SubL: Send,
{
}

unsafe impl<C: Cursor, SubL: Layout> Sync for TileIter<'_, C, SubL>
where
    C::Elem: Sync,
    SubL: Sync,
{
}

impl<C: Cursor, SubL: Layout> TileIter<'_, C, SubL> {
    pub(crate) fn new(cursor: C, outer: AffinePlan, inner: SubL) -> Self {
        let remaining = outer.len();
        Self {
            cursor,
            offsets: outer.into_offsets(),
            inner,
            remaining,
            _marker: PhantomData,
        }
    }
}

impl<C: Cursor, SubL: Layout> fmt::Debug for TileIter<'_, C, SubL> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TileIter")
            .field("remaining", &self.remaining)
            .finish_non_exhaustive()
    }
}

impl<'a, C: Cursor, SubL: Layout + Clone> Iterator for TileIter<'a, C, SubL> {
    type Item = ArrayView<'a, C, SubL>;

    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.offsets.next()?;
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
}

impl<C: Cursor, SubL: Layout + Clone> FusedIterator for TileIter<'_, C, SubL> {}

pub struct TileIterMut<'a, C: CursorMut, SubL: Layout> {
    cursor: C,
    offsets: IntoAffinePlanOffsets,
    inner: SubL,
    remaining: Option<usize>,
    _marker: PhantomData<&'a mut C>,
}

unsafe impl<C: CursorMut, SubL: Layout> Send for TileIterMut<'_, C, SubL>
where
    C::Elem: Send,
    SubL: Send,
{
}

unsafe impl<C: CursorMut, SubL: Layout> Sync for TileIterMut<'_, C, SubL>
where
    C::Elem: Sync,
    SubL: Sync,
{
}

impl<C: CursorMut, SubL: Layout> TileIterMut<'_, C, SubL> {
    pub(crate) unsafe fn new(cursor: C, outer: AffinePlan, inner: SubL) -> Self {
        let remaining = outer.len();
        Self {
            cursor,
            offsets: outer.into_offsets(),
            inner,
            remaining,
            _marker: PhantomData,
        }
    }
}

impl<C: CursorMut, SubL: Layout> fmt::Debug for TileIterMut<'_, C, SubL> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TileIterMut")
            .field("remaining", &self.remaining)
            .finish_non_exhaustive()
    }
}

impl<'a, C: CursorMut, SubL: Layout + Clone> Iterator for TileIterMut<'a, C, SubL> {
    type Item = ArrayViewMut<'a, C, SubL>;

    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.offsets.next()?;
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
}

impl<C: CursorMut, SubL: Layout + Clone> FusedIterator for TileIterMut<'_, C, SubL> {}
