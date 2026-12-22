#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;
use core::ops::ControlFlow;

use nd_core::{ArrayView, ArrayViewMut, TileIter, TileIterMut, Tiles, TilesMut};
use nd_iter::{IntoNdIter, NdIter, OrderedNdIter, SplitNdIter, TrustedNdIter};
#[cfg(feature = "alloc")]
use nd_layout::ShapeDyn;
use nd_layout::{
    IndexOwned, IndexSpace, Indices, IndicesIter, IterInOrder, Layout, Order, Ranked, Shape,
    ShapeN, SplitAt,
};
use nd_storage::{Cursor, CursorMut};

const INLINE_CAP: usize = 12;

pub unsafe trait Producer: Sized {
    type Item;
    type Shape: Shape;
    type Cursor: Clone;
    type IntoItems: Iterator<Item = Self::Item>;

    const CAN_COALESCE: bool = true;

    fn shape(&self) -> &Self::Shape;

    fn axis_stride(&self, _axis: usize) -> Option<isize> {
        None
    }

    fn into_cursor(self) -> Self::Cursor;

    fn into_items(self, order: Order) -> Self::IntoItems;

    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize);

    #[inline]
    unsafe fn advance_axis(cursor: &mut Self::Cursor, _axis: usize, step: isize, stride: isize) {
        unsafe { Self::advance_cursor(cursor, step.wrapping_mul(stride)) };
    }

    #[inline]
    unsafe fn read_at_step(
        base: &Self::Cursor,
        axis: usize,
        step: usize,
        stride: isize,
    ) -> Self::Item {
        let mut cursor = base.clone();
        unsafe { Self::advance_axis(&mut cursor, axis, step.cast_signed(), stride) };
        unsafe { Self::read_cursor(cursor) }
    }

    unsafe fn read_cursor(cursor: Self::Cursor) -> Self::Item;
}

pub unsafe trait SplitProducer: Producer {
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)>;
}

pub struct ArrayViewItems<'a, C: Cursor, L: Layout> {
    cursor: C,
    offsets: L::IntoOffsets,
    _marker: PhantomData<&'a C>,
}

impl<C: Cursor, L: Layout> fmt::Debug for ArrayViewItems<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayViewItems").finish_non_exhaustive()
    }
}

impl<'a, C: Cursor + 'a, L: Layout> Iterator for ArrayViewItems<'a, C, L> {
    type Item = C::Item<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.offsets.next()?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { cursor.read() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }
}

pub struct ArrayViewMutItems<'a, C: CursorMut, L: Layout> {
    cursor: C,
    offsets: L::IntoOffsets,
    _marker: PhantomData<&'a mut C>,
}

impl<C: CursorMut, L: Layout> fmt::Debug for ArrayViewMutItems<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayViewMutItems").finish_non_exhaustive()
    }
}

impl<'a, C: CursorMut + 'a, L: Layout> Iterator for ArrayViewMutItems<'a, C, L> {
    type Item = C::ItemMut<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.offsets.next()?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { cursor.read_mut() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }
}

#[derive(Clone, Debug)]
pub struct TileCursor<C, InnerL> {
    cursor: C,
    inner: InnerL,
}

unsafe impl<'a, C, L> Producer for ArrayView<'a, C, L>
where
    C: Cursor + 'a,
    L: Layout,
{
    type Item = C::Item<'a>;
    type Shape = <L as IndexSpace>::Shape;
    type Cursor = C;
    type IntoItems = ArrayViewItems<'a, C, L>;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.layout().shape()
    }

    #[inline]
    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.layout().axis_stride(axis)
    }

    #[inline]
    fn into_cursor(self) -> Self::Cursor {
        self.into_parts().0
    }

    #[inline]
    fn into_items(self, order: Order) -> Self::IntoItems {
        let (cursor, layout) = self.into_parts();
        ArrayViewItems {
            cursor,
            offsets: layout.into_offsets(order),
            _marker: PhantomData,
        }
    }

    #[inline]
    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize) {
        unsafe { cursor.advance(offset) };
    }

    #[inline]
    unsafe fn read_cursor(cursor: Self::Cursor) -> Self::Item {
        unsafe { cursor.read() }
    }
}

unsafe impl<'a, C, L> SplitProducer for ArrayView<'a, C, L>
where
    C: Cursor + 'a,
    L: Layout + SplitAt<Part = L>,
{
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (cursor, layout) = self.into_parts();
        let (left_layout, right_layout, delta) = layout.split_at(axis, index)?.into_parts();
        let mut right_cursor = cursor;
        unsafe { right_cursor.advance(delta) };
        let left = unsafe { ArrayView::from_raw_parts(cursor, left_layout) };
        let right = unsafe { ArrayView::from_raw_parts(right_cursor, right_layout) };
        Some((left, right))
    }
}

unsafe impl<'a, C, L> Producer for ArrayViewMut<'a, C, L>
where
    C: CursorMut + 'a,
    L: Layout,
{
    type Item = C::ItemMut<'a>;
    type Shape = <L as IndexSpace>::Shape;
    type Cursor = C;
    type IntoItems = ArrayViewMutItems<'a, C, L>;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.layout().shape()
    }

    #[inline]
    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.layout().axis_stride(axis)
    }

    #[inline]
    fn into_cursor(self) -> Self::Cursor {
        self.into_parts().0
    }

    #[inline]
    fn into_items(self, order: Order) -> Self::IntoItems {
        let (cursor, layout) = self.into_parts();
        ArrayViewMutItems {
            cursor,
            offsets: layout.into_offsets(order),
            _marker: PhantomData,
        }
    }

    #[inline]
    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize) {
        unsafe { cursor.advance(offset) };
    }

    #[inline]
    unsafe fn read_cursor(mut cursor: Self::Cursor) -> Self::Item {
        unsafe { cursor.read_mut() }
    }
}

unsafe impl<'a, C, L> SplitProducer for ArrayViewMut<'a, C, L>
where
    C: CursorMut + 'a,
    L: Layout + SplitAt<Part = L>,
{
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (cursor, layout) = self.into_parts();
        let (left_layout, right_layout, delta) = layout.split_at(axis, index)?.into_parts();
        let mut right_cursor = cursor;
        unsafe { right_cursor.advance(delta) };
        let left = unsafe { ArrayViewMut::from_raw_parts(cursor, left_layout) };
        let right = unsafe { ArrayViewMut::from_raw_parts(right_cursor, right_layout) };
        Some((left, right))
    }
}

unsafe impl<'a, C, OuterL, InnerL> Producer for Tiles<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Layout,
    InnerL: Layout + Clone,
{
    type Item = ArrayView<'a, C, InnerL>;
    type Shape = <OuterL as IndexSpace>::Shape;
    type Cursor = TileCursor<C, InnerL>;
    type IntoItems = TileIter<'a, C, OuterL, InnerL>;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        Self::shape(self)
    }

    #[inline]
    fn axis_stride(&self, axis: usize) -> Option<isize> {
        Self::axis_stride(self, axis)
    }

    #[inline]
    fn into_cursor(self) -> Self::Cursor {
        let (cursor, _outer, inner) = self.into_raw_parts();
        TileCursor { cursor, inner }
    }

    #[inline]
    fn into_items(self, order: Order) -> Self::IntoItems {
        self.into_iter_in(order)
    }

    #[inline]
    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize) {
        unsafe { cursor.cursor.advance(offset) };
    }

    #[inline]
    unsafe fn read_cursor(cursor: Self::Cursor) -> Self::Item {
        unsafe { ArrayView::from_raw_parts(cursor.cursor, cursor.inner) }
    }
}

unsafe impl<'a, C, OuterL, InnerL> SplitProducer for Tiles<'a, C, OuterL, InnerL>
where
    C: Cursor + 'a,
    OuterL: Layout + SplitAt<Part = OuterL>,
    InnerL: Layout + Clone,
{
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (cursor, outer, inner) = self.into_raw_parts();
        let (left_outer, right_outer, delta) = outer.split_at(axis, index)?.into_parts();
        let mut right_cursor = cursor;
        unsafe { right_cursor.advance(delta) };
        let left = unsafe { Self::from_raw_parts(cursor, left_outer, inner.clone()) };
        let right = unsafe { Self::from_raw_parts(right_cursor, right_outer, inner) };
        Some((left, right))
    }
}

unsafe impl<'a, C, OuterL, InnerL> Producer for TilesMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'a,
    OuterL: Layout,
    InnerL: Layout + Clone,
{
    type Item = ArrayViewMut<'a, C, InnerL>;
    type Shape = <OuterL as IndexSpace>::Shape;
    type Cursor = TileCursor<C, InnerL>;
    type IntoItems = TileIterMut<'a, C, OuterL, InnerL>;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        Self::shape(self)
    }

    #[inline]
    fn axis_stride(&self, axis: usize) -> Option<isize> {
        Self::axis_stride(self, axis)
    }

    #[inline]
    fn into_cursor(self) -> Self::Cursor {
        let (cursor, _outer, inner) = self.into_raw_parts();
        TileCursor { cursor, inner }
    }

    #[inline]
    fn into_items(self, order: Order) -> Self::IntoItems {
        self.into_iter_in(order)
    }

    #[inline]
    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize) {
        unsafe { cursor.cursor.advance(offset) };
    }

    #[inline]
    unsafe fn read_cursor(cursor: Self::Cursor) -> Self::Item {
        unsafe { ArrayViewMut::from_raw_parts(cursor.cursor, cursor.inner) }
    }
}

unsafe impl<'a, C, OuterL, InnerL> SplitProducer for TilesMut<'a, C, OuterL, InnerL>
where
    C: CursorMut + 'a,
    OuterL: Layout + SplitAt<Part = OuterL>,
    InnerL: Layout + Clone,
{
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (cursor, outer, inner) = self.into_raw_parts();
        let (left_outer, right_outer, delta) = outer.split_at(axis, index)?.into_parts();
        let mut right_cursor = cursor;
        unsafe { right_cursor.advance(delta) };
        let left = unsafe { Self::from_raw_parts(cursor, left_outer, inner.clone()) };
        let right = unsafe { Self::from_raw_parts(right_cursor, right_outer, inner) };
        Some((left, right))
    }
}

unsafe impl<const N: usize> Producer for Indices<ShapeN<N>> {
    type Item = [usize; N];
    type Shape = ShapeN<N>;
    type Cursor = [usize; N];
    type IntoItems = IndicesIter<ShapeN<N>>;

    const CAN_COALESCE: bool = false;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        Self::shape(self)
    }

    #[inline]
    fn axis_stride(&self, axis: usize) -> Option<isize> {
        (axis < N).then_some(0)
    }

    #[inline]
    fn into_cursor(self) -> Self::Cursor {
        *self.origin().as_array()
    }

    #[inline]
    fn into_items(self, order: Order) -> Self::IntoItems {
        self.iter_in(order)
    }

    #[inline]
    unsafe fn advance_cursor(_cursor: &mut Self::Cursor, _offset: isize) {}

    #[inline]
    unsafe fn advance_axis(cursor: &mut Self::Cursor, axis: usize, step: isize, _stride: isize) {
        if let Some(slot) = cursor.get_mut(axis) {
            *slot = slot.wrapping_add_signed(step);
        }
    }

    #[inline]
    unsafe fn read_at_step(
        base: &Self::Cursor,
        axis: usize,
        step: usize,
        _stride: isize,
    ) -> Self::Item {
        core::array::from_fn(|i| {
            let v = base.get(i).copied().unwrap_or(0);
            if i == axis { v.wrapping_add(step) } else { v }
        })
    }

    #[inline]
    unsafe fn read_cursor(cursor: Self::Cursor) -> Self::Item {
        cursor
    }
}

unsafe impl<const N: usize> SplitProducer for Indices<ShapeN<N>> {
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        Self::split_at(self, axis, index)
    }
}

#[cfg(feature = "alloc")]
unsafe impl Producer for Indices<ShapeDyn> {
    type Item = Vec<usize>;
    type Shape = ShapeDyn;
    type Cursor = ();
    type IntoItems = IndicesIter<ShapeDyn>;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        Self::shape(self)
    }

    #[inline]
    fn into_cursor(self) -> Self::Cursor {}

    #[inline]
    fn into_items(self, order: Order) -> Self::IntoItems {
        self.iter_in(order)
    }

    #[inline]
    unsafe fn advance_cursor(_cursor: &mut Self::Cursor, _offset: isize) {}

    #[inline]
    unsafe fn read_cursor(_cursor: Self::Cursor) -> Self::Item {
        Vec::new()
    }
}

#[cfg(feature = "alloc")]
unsafe impl SplitProducer for Indices<ShapeDyn> {
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        Self::split_at(self, axis, index)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ZipError {
    ShapeMismatch,
}

impl fmt::Display for ZipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch => f.write_str("zip producer shapes do not match"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ZipAxis<const K: usize> {
    axis: usize,
    len: usize,
    strides: [isize; K],
}

#[derive(Clone, Debug)]
enum AxisStorage<const K: usize> {
    Inline {
        axes: [ZipAxis<K>; INLINE_CAP],
        len: usize,
    },
    #[cfg(feature = "alloc")]
    Heap(Vec<ZipAxis<K>>),
}

impl<const K: usize> AxisStorage<K> {
    fn as_slice(&self) -> &[ZipAxis<K>] {
        match self {
            Self::Inline { axes, len } => axes.get(..*len).unwrap_or(&[]),
            #[cfg(feature = "alloc")]
            Self::Heap(axes) => axes.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [ZipAxis<K>] {
        match self {
            Self::Inline { axes, len } => axes.get_mut(..*len).unwrap_or(&mut []),
            #[cfg(feature = "alloc")]
            Self::Heap(axes) => axes.as_mut_slice(),
        }
    }
}

#[derive(Clone, Debug)]
struct ZipPlan<const K: usize> {
    outer: AxisStorage<K>,
    inner: ZipAxis<K>,
    is_empty: bool,
}

impl<const K: usize> ZipPlan<K> {
    #[inline]
    fn build<Sh: Shape, F>(
        shape: &Sh,
        allow_coalesce: bool,
        order: Option<Order>,
        mut strides_for_axis: F,
    ) -> Option<Self>
    where
        F: FnMut(usize) -> Option<[isize; K]>,
    {
        let rank = shape.ndim();
        let mut is_empty = false;
        let mut raw_inline = [ZipAxis {
            axis: 0,
            len: 0,
            strides: [0; K],
        }; INLINE_CAP];
        let mut raw_inline_len = 0_usize;
        #[cfg(feature = "alloc")]
        let mut raw_heap = Vec::new();
        let use_heap = rank > INLINE_CAP;

        #[cfg(not(feature = "alloc"))]
        if use_heap {
            return None;
        }

        for axis in 0..rank {
            let len = shape.axis_len(axis).unwrap_or(0);
            if len == 0 {
                is_empty = true;
            }
            if !allow_coalesce && isize::try_from(len).is_err() {
                return None;
            }
            let strides = strides_for_axis(axis)?;
            if len > 1 {
                let entry = ZipAxis { axis, len, strides };
                if use_heap {
                    #[cfg(feature = "alloc")]
                    raw_heap.push(entry);
                } else if let Some(slot) = raw_inline.get_mut(raw_inline_len) {
                    *slot = entry;
                    raw_inline_len += 1;
                }
            }
        }

        if is_empty {
            return Some(Self {
                outer: AxisStorage::Inline {
                    axes: [ZipAxis {
                        axis: 0,
                        len: 0,
                        strides: [0; K],
                    }; INLINE_CAP],
                    len: 0,
                },
                inner: ZipAxis {
                    axis: 0,
                    len: 0,
                    strides: [0; K],
                },
                is_empty: true,
            });
        }

        let mut storage = if use_heap {
            #[cfg(feature = "alloc")]
            {
                AxisStorage::Heap(raw_heap)
            }
            #[cfg(not(feature = "alloc"))]
            {
                return None;
            }
        } else {
            AxisStorage::Inline {
                axes: raw_inline,
                len: raw_inline_len,
            }
        };

        let (inner, outer_len) = match order {
            Some(order) => {
                if order == Order::ColMajor {
                    storage.as_mut_slice().reverse();
                }
                select_and_coalesce_inner_ordered(&mut storage, allow_coalesce)
            }
            None => select_and_coalesce_inner_unordered(&mut storage, allow_coalesce),
        };

        match &mut storage {
            AxisStorage::Inline { len, .. } => *len = outer_len,
            #[cfg(feature = "alloc")]
            AxisStorage::Heap(axes) => axes.truncate(outer_len),
        }

        Some(Self {
            outer: storage,
            inner,
            is_empty: false,
        })
    }

    #[inline]
    fn run<B, F>(&self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, [isize; K]) -> B,
    {
        if self.is_empty {
            return init;
        }
        let outer = self.outer.as_slice();
        let inner = self.inner;
        match outer {
            [] => {
                let mut offsets = [0_isize; K];
                for _ in 0..inner.len {
                    init = f(init, offsets);
                    for (off, &stride) in offsets.iter_mut().zip(inner.strides.iter()) {
                        *off = off.wrapping_add(stride);
                    }
                }
                return init;
            }
            &[o0] => {
                let mut base = [0_isize; K];
                for _ in 0..o0.len {
                    let mut offsets = base;
                    for _ in 0..inner.len {
                        init = f(init, offsets);
                        for (off, &stride) in offsets.iter_mut().zip(inner.strides.iter()) {
                            *off = off.wrapping_add(stride);
                        }
                    }
                    for (b, &s) in base.iter_mut().zip(o0.strides.iter()) {
                        *b = b.wrapping_add(s);
                    }
                }
                return init;
            }
            &[o0, o1] => {
                let mut base1 = [0_isize; K];
                for _ in 0..o1.len {
                    let mut base0 = base1;
                    for _ in 0..o0.len {
                        let mut offsets = base0;
                        for _ in 0..inner.len {
                            init = f(init, offsets);
                            for (off, &stride) in offsets.iter_mut().zip(inner.strides.iter()) {
                                *off = off.wrapping_add(stride);
                            }
                        }
                        for (b, &s) in base0.iter_mut().zip(o0.strides.iter()) {
                            *b = b.wrapping_add(s);
                        }
                    }
                    for (b, &s) in base1.iter_mut().zip(o1.strides.iter()) {
                        *b = b.wrapping_add(s);
                    }
                }
                return init;
            }
            _ => {}
        }

        let outer_len = outer.len();
        if outer_len <= INLINE_CAP {
            let mut coords = [0_usize; INLINE_CAP];
            let mut base = [0_isize; K];
            loop {
                let mut offsets = base;
                for _ in 0..inner.len {
                    init = f(init, offsets);
                    for (off, &stride) in offsets.iter_mut().zip(inner.strides.iter()) {
                        *off = off.wrapping_add(stride);
                    }
                }
                let Some(coord_slice) = coords.get_mut(..outer_len) else {
                    break;
                };
                if !advance_outer(outer, coord_slice, &mut base) {
                    break;
                }
            }
            return init;
        }

        #[cfg(feature = "alloc")]
        {
            let mut coords = alloc::vec![0_usize; outer_len];
            let mut base = [0_isize; K];
            loop {
                let mut offsets = base;
                for _ in 0..inner.len {
                    init = f(init, offsets);
                    for (off, &stride) in offsets.iter_mut().zip(inner.strides.iter()) {
                        *off = off.wrapping_add(stride);
                    }
                }
                if !advance_outer(outer, &mut coords, &mut base) {
                    break;
                }
            }
        }
        init
    }

    #[inline]
    fn try_run_indexed<Sh, B, F>(&self, shape: &Sh, mut init: B, mut f: F) -> ControlFlow<B, B>
    where
        Sh: IndexOwned,
        F: FnMut(B, &<Sh as IndexSpace>::Index, [isize; K]) -> ControlFlow<B, B>,
    {
        if self.is_empty {
            return ControlFlow::Continue(init);
        }
        let mut logical = shape.zero_index();
        let outer = self.outer.as_slice();
        let inner = self.inner;
        if outer.is_empty() {
            let mut offsets = [0_isize; K];
            for step in 0..inner.len {
                if let Some(slot) = Sh::index_as_mut_slice(&mut logical).get_mut(inner.axis) {
                    *slot = step;
                }
                match f(init, Sh::index_ref(&logical), offsets) {
                    ControlFlow::Continue(next) => init = next,
                    ControlFlow::Break(done) => return ControlFlow::Break(done),
                }
                for (off, &stride) in offsets.iter_mut().zip(inner.strides.iter()) {
                    *off = off.wrapping_add(stride);
                }
            }
            return ControlFlow::Continue(init);
        }

        let outer_len = outer.len();
        if outer_len <= INLINE_CAP {
            let mut coords = [0_usize; INLINE_CAP];
            let mut base = [0_isize; K];
            loop {
                let mut offsets = base;
                for step in 0..inner.len {
                    if let Some(slot) = Sh::index_as_mut_slice(&mut logical).get_mut(inner.axis) {
                        *slot = step;
                    }
                    match f(init, Sh::index_ref(&logical), offsets) {
                        ControlFlow::Continue(next) => init = next,
                        ControlFlow::Break(done) => return ControlFlow::Break(done),
                    }
                    for (off, &stride) in offsets.iter_mut().zip(inner.strides.iter()) {
                        *off = off.wrapping_add(stride);
                    }
                }
                let Some(coord_slice) = coords.get_mut(..outer_len) else {
                    break;
                };
                if !advance_outer_indexed::<K, Sh>(outer, coord_slice, &mut logical, &mut base) {
                    break;
                }
            }
            return ControlFlow::Continue(init);
        }

        #[cfg(feature = "alloc")]
        {
            let mut coords = alloc::vec![0_usize; outer_len];
            let mut base = [0_isize; K];
            loop {
                let mut offsets = base;
                for step in 0..inner.len {
                    if let Some(slot) = Sh::index_as_mut_slice(&mut logical).get_mut(inner.axis) {
                        *slot = step;
                    }
                    match f(init, Sh::index_ref(&logical), offsets) {
                        ControlFlow::Continue(next) => init = next,
                        ControlFlow::Break(done) => return ControlFlow::Break(done),
                    }
                    for (off, &stride) in offsets.iter_mut().zip(inner.strides.iter()) {
                        *off = off.wrapping_add(stride);
                    }
                }
                if !advance_outer_indexed::<K, Sh>(outer, &mut coords, &mut logical, &mut base) {
                    break;
                }
            }
        }
        ControlFlow::Continue(init)
    }
}

#[inline]
fn select_and_coalesce_inner_unordered<const K: usize>(
    storage: &mut AxisStorage<K>,
    allow_coalesce: bool,
) -> (ZipAxis<K>, usize) {
    let slice = storage.as_mut_slice();
    let Some(last_idx) = slice.len().checked_sub(1) else {
        return (
            ZipAxis {
                axis: 0,
                len: 1,
                strides: [0; K],
            },
            0,
        );
    };

    let mut best_idx = last_idx;
    let mut best_key = slice
        .get(best_idx)
        .map_or((u128::MAX, usize::MAX), |ax| axis_sort_key(ax.strides));
    for (idx, ax) in slice.iter().enumerate().rev().skip(1) {
        let key = axis_sort_key(ax.strides);
        if key < best_key {
            best_key = key;
            best_idx = idx;
        }
    }
    slice.swap(best_idx, last_idx);
    let mut inner = slice.get(last_idx).copied().unwrap_or(ZipAxis {
        axis: 0,
        len: 1,
        strides: [0; K],
    });

    let mut outer_len = last_idx;
    if !allow_coalesce {
        return (inner, outer_len);
    }
    let mut merged = true;
    while merged && outer_len > 0 {
        merged = false;
        let outer_slice = storage
            .as_mut_slice()
            .get_mut(..outer_len)
            .unwrap_or(&mut []);
        let mut match_idx = None;
        for (idx, candidate) in outer_slice.iter().enumerate().rev() {
            if can_coalesce(*candidate, inner) {
                match_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = match_idx
            && let Some(&candidate) = outer_slice.get(idx)
            && let Some(new_len) = inner.len.checked_mul(candidate.len)
        {
            inner.len = new_len;
            let mut pos = idx;
            while pos + 1 < outer_len {
                if let Some(&next) = outer_slice.get(pos + 1)
                    && let Some(slot) = outer_slice.get_mut(pos)
                {
                    *slot = next;
                }
                pos += 1;
            }
            outer_len -= 1;
            merged = true;
        }
    }

    (inner, outer_len)
}

fn axis_sort_key<const K: usize>(strides: [isize; K]) -> (u128, usize) {
    let mut sum = 0_u128;
    let mut non_unit = 0_usize;
    for stride in strides {
        let abs = stride.unsigned_abs();
        sum = sum.saturating_add(abs as u128);
        if abs > 1 {
            non_unit += 1;
        }
    }
    (sum, non_unit)
}

fn select_and_coalesce_inner_ordered<const K: usize>(
    storage: &mut AxisStorage<K>,
    allow_coalesce: bool,
) -> (ZipAxis<K>, usize) {
    let slice = storage.as_mut_slice();
    let Some(last_idx) = slice.len().checked_sub(1) else {
        return (
            ZipAxis {
                axis: 0,
                len: 1,
                strides: [0; K],
            },
            0,
        );
    };

    let mut inner = slice.get(last_idx).copied().unwrap_or(ZipAxis {
        axis: 0,
        len: 1,
        strides: [0; K],
    });

    let mut outer_len = last_idx;
    if !allow_coalesce {
        return (inner, outer_len);
    }
    while outer_len > 0 {
        let outer_slice = storage
            .as_mut_slice()
            .get_mut(..outer_len)
            .unwrap_or(&mut []);
        let idx = outer_len - 1;
        let Some(&candidate) = outer_slice.get(idx) else {
            break;
        };
        if can_coalesce(candidate, inner)
            && let Some(new_len) = inner.len.checked_mul(candidate.len)
        {
            inner.len = new_len;
            outer_len -= 1;
        } else {
            break;
        }
    }

    (inner, outer_len)
}

fn can_coalesce<const K: usize>(outer: ZipAxis<K>, inner: ZipAxis<K>) -> bool {
    let Ok(inner_len) = isize::try_from(inner.len) else {
        return false;
    };
    for (&o_stride, &i_stride) in outer.strides.iter().zip(inner.strides.iter()) {
        if i_stride.checked_mul(inner_len) != Some(o_stride) {
            return false;
        }
    }
    true
}

fn advance_outer<const K: usize>(
    outer: &[ZipAxis<K>],
    coords: &mut [usize],
    base: &mut [isize; K],
) -> bool {
    for (axis, coord) in outer.iter().zip(coords.iter_mut()).rev() {
        let cur = *coord;
        if cur + 1 < axis.len {
            *coord = cur + 1;
            for (off, &stride) in base.iter_mut().zip(axis.strides.iter()) {
                *off = off.wrapping_add(stride);
            }
            return true;
        }
        *coord = 0;
        let Ok(reset) = isize::try_from(cur) else {
            recompute_base(outer, coords, base);
            return true;
        };
        for (off, &stride) in base.iter_mut().zip(axis.strides.iter()) {
            *off = off.wrapping_sub(reset.wrapping_mul(stride));
        }
    }
    false
}

fn advance_outer_indexed<const K: usize, Sh: IndexOwned>(
    outer: &[ZipAxis<K>],
    coords: &mut [usize],
    logical: &mut Sh::OwnedIndex,
    base: &mut [isize; K],
) -> bool {
    let logical_slice = Sh::index_as_mut_slice(logical);
    for (axis, coord) in outer.iter().zip(coords.iter_mut()).rev() {
        let cur = *coord;
        if cur + 1 < axis.len {
            let next = cur + 1;
            *coord = next;
            if let Some(slot) = logical_slice.get_mut(axis.axis) {
                *slot = next;
            }
            for (off, &stride) in base.iter_mut().zip(axis.strides.iter()) {
                *off = off.wrapping_add(stride);
            }
            return true;
        }
        *coord = 0;
        if let Some(slot) = logical_slice.get_mut(axis.axis) {
            *slot = 0;
        }
        let Ok(reset) = isize::try_from(cur) else {
            recompute_base(outer, coords, base);
            return true;
        };
        for (off, &stride) in base.iter_mut().zip(axis.strides.iter()) {
            *off = off.wrapping_sub(reset.wrapping_mul(stride));
        }
    }
    false
}

fn recompute_base<const K: usize>(outer: &[ZipAxis<K>], coords: &[usize], base: &mut [isize; K]) {
    *base = [0_isize; K];
    for (axis, &coord) in outer.iter().zip(coords.iter()) {
        if coord > 0 {
            let Ok(coord_isize) = isize::try_from(coord) else {
                continue;
            };
            for (off, &stride) in base.iter_mut().zip(axis.strides.iter()) {
                *off = off.wrapping_add(coord_isize.wrapping_mul(stride));
            }
        }
    }
}

fn shapes_equal<A: Shape, B: Shape>(a: &A, b: &B) -> bool {
    let rank = a.ndim();
    if rank != b.ndim() {
        return false;
    }
    for axis in 0..rank {
        if a.axis_len(axis) != b.axis_len(axis) {
            return false;
        }
    }
    true
}

#[derive(Debug)]
#[must_use = "zippers are lazy and do nothing unless consumed"]
pub struct Zip<P> {
    producers: P,
}

#[derive(Debug)]
pub struct ZipIter<P> {
    producers: P,
    order: Option<Order>,
}

impl<P0: Producer> From<P0> for Zip<(P0,)> {
    #[inline]
    fn from(p0: P0) -> Self {
        Self { producers: (p0,) }
    }
}

macro_rules! first_ident {
    ($first:ident $(, $rest:ident)*) => {
        $first
    };
}

macro_rules! zip_fold_fallback {
    ($order:expr, $init:expr, $f:expr; ($p0:ident, $r0:ident) $(, ($p:ident, $r:ident))*) => {{
        let fallback_order = $order;
        let $r0 = $p0.into_items(fallback_order);
        $(let mut $r = $p.into_items(fallback_order);)*
        $r0.fold($init, |acc, $p0| {
            $(let Some($p) = $r.next() else {
                return acc;
            };)*
            $f(acc, $p0 $(, $p)*)
        })
    }};
}

macro_rules! zip_fold_lockstep {
    ($plan:expr, $init:expr, $f:expr; $(($P:ident, $p:ident, $c:ident, $i:tt)),+) => {{
        let mut init = $init;
        if !$plan.is_empty {
            let outer = $plan.outer.as_slice();
            let inner = $plan.inner;
            $(let mut $c = $p.into_cursor();)+
            if outer.is_empty() {
                for step_idx in 0..inner.len {
                    init = $f(
                        init,
                        $(unsafe {
                            $P::read_at_step(
                                &$c,
                                inner.axis,
                                step_idx,
                                inner.strides.get($i).copied().unwrap_or(0),
                            )
                        }),+
                    );
                }
            } else {
                let outer_len = outer.len();
                let mut inline_coords = [0_usize; INLINE_CAP];
                #[cfg(feature = "alloc")]
                let mut heap_coords = if outer_len > INLINE_CAP {
                    alloc::vec![0_usize; outer_len]
                } else {
                    Vec::new()
                };
                let coords: &mut [usize] = if outer_len <= INLINE_CAP {
                    inline_coords.get_mut(..outer_len).unwrap_or(&mut [])
                } else {
                    #[cfg(feature = "alloc")]
                    {
                        heap_coords.as_mut_slice()
                    }
                    #[cfg(not(feature = "alloc"))]
                    {
                        &mut []
                    }
                };
                loop {
                    for step_idx in 0..inner.len {
                        init = $f(
                            init,
                            $(unsafe {
                                $P::read_at_step(
                                    &$c,
                                    inner.axis,
                                    step_idx,
                                    inner.strides.get($i).copied().unwrap_or(0),
                                )
                            }),+
                        );
                    }
                    let mut advanced = false;
                    for (ax, coord) in outer.iter().zip(coords.iter_mut()).rev() {
                        let cur = *coord;
                        if cur + 1 < ax.len {
                            *coord = cur + 1;
                            $(
                                let stride = ax.strides.get($i).copied().unwrap_or(0);
                                unsafe { $P::advance_axis(&mut $c, ax.axis, 1, stride) };
                            )+
                            advanced = true;
                            break;
                        }
                        *coord = 0;
                        let reset = cur.cast_signed().wrapping_neg();
                        $(
                            let stride = ax.strides.get($i).copied().unwrap_or(0);
                            unsafe { $P::advance_axis(&mut $c, ax.axis, reset, stride) };
                        )+
                    }
                    if !advanced {
                        break;
                    }
                }
            }
        }
        init
    }};
}

macro_rules! zip_try_fold_indexed_lockstep {
    ($plan:expr, $shape:expr, $init:expr, $f:expr; $(($P:ident, $p:ident, $c:ident, $i:tt)),+) => {{
        let mut init = $init;
        if !$plan.is_empty {
            let mut logical = $shape.zero_index();
            let outer = $plan.outer.as_slice();
            let inner = $plan.inner;
            $(let mut $c = $p.into_cursor();)+
            if outer.is_empty() {
                for step_idx in 0..inner.len {
                    if let Some(slot) = <P0::Shape as IndexOwned>::index_as_mut_slice(&mut logical).get_mut(inner.axis) {
                        *slot = step_idx;
                    }
                    let item = (
                        $(unsafe {
                            $P::read_at_step(
                                &$c,
                                inner.axis,
                                step_idx,
                                inner.strides.get($i).copied().unwrap_or(0),
                            )
                        },)+
                    );
                    match $f(init, <P0::Shape as IndexOwned>::index_ref(&logical), item) {
                        ControlFlow::Continue(next) => init = next,
                        ControlFlow::Break(done) => return ControlFlow::Break(done),
                    }
                }
            } else {
                let outer_len = outer.len();
                let mut inline_coords = [0_usize; INLINE_CAP];
                #[cfg(feature = "alloc")]
                let mut heap_coords = if outer_len > INLINE_CAP {
                    alloc::vec![0_usize; outer_len]
                } else {
                    Vec::new()
                };
                let coords: &mut [usize] = if outer_len <= INLINE_CAP {
                    inline_coords.get_mut(..outer_len).unwrap_or(&mut [])
                } else {
                    #[cfg(feature = "alloc")]
                    {
                        heap_coords.as_mut_slice()
                    }
                    #[cfg(not(feature = "alloc"))]
                    {
                        &mut []
                    }
                };
                loop {
                    for step_idx in 0..inner.len {
                        if let Some(slot) = <P0::Shape as IndexOwned>::index_as_mut_slice(&mut logical).get_mut(inner.axis) {
                            *slot = step_idx;
                        }
                        let item = (
                            $(unsafe {
                                $P::read_at_step(
                                    &$c,
                                    inner.axis,
                                    step_idx,
                                    inner.strides.get($i).copied().unwrap_or(0),
                                )
                            },)+
                        );
                        match $f(init, <P0::Shape as IndexOwned>::index_ref(&logical), item) {
                            ControlFlow::Continue(next) => init = next,
                            ControlFlow::Break(done) => return ControlFlow::Break(done),
                        }
                    }
                    let mut advanced = false;
                    let logical_slice = <P0::Shape as IndexOwned>::index_as_mut_slice(&mut logical);
                    for (ax, coord) in outer.iter().zip(coords.iter_mut()).rev() {
                        let cur = *coord;
                        if cur + 1 < ax.len {
                            let next = cur + 1;
                            *coord = next;
                            if let Some(slot) = logical_slice.get_mut(ax.axis) {
                                *slot = next;
                            }
                            $(
                                let stride = ax.strides.get($i).copied().unwrap_or(0);
                                unsafe { $P::advance_axis(&mut $c, ax.axis, 1, stride) };
                            )+
                            advanced = true;
                            break;
                        }
                        *coord = 0;
                        if let Some(slot) = logical_slice.get_mut(ax.axis) {
                            *slot = 0;
                        }
                        if cur > 0 {
                            let reset = cur.cast_signed().wrapping_neg();
                            $(
                                let stride = ax.strides.get($i).copied().unwrap_or(0);
                                unsafe { $P::advance_axis(&mut $c, ax.axis, reset, stride) };
                            )+
                        }
                    }
                    if !advanced {
                        break;
                    }
                }
            }
        }
        ControlFlow::Continue(init)
    }};
}

#[derive(Debug)]
pub struct ZipOrdIter<P> {
    producers: P,
    order: Order,
}

#[derive(Debug)]
pub struct ZipUnordIter<P> {
    producers: P,
}

#[derive(Debug)]
pub struct ZipIntoIter<I> {
    iters: I,
}

macro_rules! impl_zip_arity {
    ($k:expr; $(($P:ident, $p:ident, $c:ident, $l:ident, $r:ident, $i:tt)),+) => {
        impl<$($P: Producer),+> Zip<($($P,)+)> {
            pub fn shape(&self) -> &P0::Shape {
                self.producers.0.shape()
            }

            pub fn try_split_at(self, axis: usize, index: usize) -> Option<(Self, Self)>
            where
                $($P: SplitProducer,)+
            {
                let ($($p,)+) = self.producers;
                $(let ($l, $r) = $p.split_at(axis, index)?;)+
                Some((
                    Zip { producers: ($($l,)+) },
                    Zip { producers: ($($r,)+) },
                ))
            }

            #[track_caller]
            pub fn split_at(self, axis: usize, index: usize) -> (Self, Self)
            where
                $($P: SplitProducer,)+
            {
                let ndim = self.producers.0.shape().ndim();
                let axis_len = self.producers.0.shape().axis_len(axis);
                let Some(pair) = self.try_split_at(axis, index) else {
                    panic_zip_split_at(axis, index, ndim, axis_len);
                };
                pair
            }

            #[inline]
            pub fn iter_ord(self, order: Order) -> ZipIter<($($P,)+)> {
                ZipIter {
                    producers: self.producers,
                    order: Some(order),
                }
            }

            #[inline]
            pub fn iter_unord(self) -> ZipIter<($($P,)+)> {
                ZipIter {
                    producers: self.producers,
                    order: None,
                }
            }
        }

        impl<$($P: Producer),+> ZipIter<($($P,)+)> {
            pub fn for_each<F>(self, mut f: F)
            where
                F: FnMut($($P::Item),+),
            {
                self.fold((), |(), $($p),+| f($($p),+));
            }

            #[inline]
            pub fn fold<B, F>(self, init: B, mut f: F) -> B
            where
                F: FnMut(B, $($P::Item),+) -> B,
            {
                let order = self.order;
                let ($($p,)+) = self.producers;
                let allow_coalesce = const { $($P::CAN_COALESCE)&&+ };
                let shape = first_ident!($($p),+).shape();
                match ZipPlan::<$k>::build(shape, allow_coalesce, order, |axis| {
                    Some([$(
                        $p.axis_stride(axis)?
                    ),+])
                }) {
                    Some(plan) => {
                        if allow_coalesce {
                            $(let $c = $p.into_cursor();)+
                            plan.run(init, |acc, offsets| {
                                $(
                                    let mut $p = $c.clone();
                                    let offset = offsets.get($i).copied().unwrap_or(0);
                                    unsafe { $P::advance_cursor(&mut $p, offset) };
                                    let $p = unsafe { $P::read_cursor($p) };
                                )+
                                f(acc, $($p),+)
                            })
                        } else {
                            zip_fold_lockstep!(plan, init, f; $(($P, $p, $c, $i)),+)
                        }
                    }
                    None => zip_fold_fallback!(order.unwrap_or(Order::RowMajor), init, f; $(($p, $r)),+),
                }
            }
        }

        impl<$($P: Iterator),+> Iterator for ZipIntoIter<($($P,)+)> {
            type Item = ($($P::Item,)+);

            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                Some(($(self.iters.$i.next()?,)+))
            }

            #[inline]
            fn size_hint(&self) -> (usize, Option<usize>) {
                self.iters.0.size_hint()
            }
        }

        impl<$($P: Producer),+> IntoIterator for ZipOrdIter<($($P,)+)> {
            type Item = ($($P::Item,)+);
            type IntoIter = ZipIntoIter<($($P::IntoItems,)+)>;

            #[inline]
            fn into_iter(self) -> Self::IntoIter {
                let order = self.order;
                let ($($p,)+) = self.producers;
                ZipIntoIter {
                    iters: ($($p.into_items(order),)+),
                }
            }
        }

        impl<$($P: Producer),+> NdIter for ZipOrdIter<($($P,)+)>
        where
            P0::Shape: IndexOwned + Clone,
            Indices<P0::Shape>: From<P0::Shape> + IterInOrder<P0::Shape>,
            IndicesIter<P0::Shape>: Iterator<Item = <P0::Shape as IndexOwned>::OwnedIndex>,
            <P0::Shape as IndexOwned>::OwnedIndex: Borrow<<P0::Shape as IndexSpace>::Index>,
        {
            type Item = ($($P::Item,)+);
            type Shape = P0::Shape;

            #[inline]
            fn shape(&self) -> &Self::Shape {
                self.producers.0.shape()
            }

            #[inline]
            fn fold<B, F>(self, init: B, mut f: F) -> B
            where
                F: FnMut(B, Self::Item) -> B,
            {
                let zip_iter = ZipIter {
                    producers: self.producers,
                    order: Some(self.order),
                };
                zip_iter.fold(init, |acc, $($p),+| f(acc, ($($p,)+)))
            }

            #[inline]
            fn try_fold_indexed<B, F>(self, mut init: B, mut f: F) -> ControlFlow<B, B>
            where
                F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
            {
                let order = self.order;
                let ($($p,)+) = self.producers;
                let allow_coalesce = const { $($P::CAN_COALESCE)&&+ };
                let shape = first_ident!($($p),+).shape().clone();
                match ZipPlan::<$k>::build(&shape, false, Some(order), |axis| {
                    Some([$($p.axis_stride(axis)?),+])
                }) {
                    Some(plan) => {
                        if allow_coalesce {
                            $(let $c = $p.into_cursor();)+
                            plan.try_run_indexed(&shape, init, |acc, idx, offsets| {
                                $(
                                    let mut $p = $c.clone();
                                    let offset = offsets.get($i).copied().unwrap_or(0);
                                    unsafe { $P::advance_cursor(&mut $p, offset) };
                                    let $p = unsafe { $P::read_cursor($p) };
                                )+
                                f(acc, idx, ($($p,)+))
                            })
                        } else {
                            zip_try_fold_indexed_lockstep!(plan, &shape, init, f; $(($P, $p, $c, $i)),+)
                        }
                    }
                    None => {
                        let indices = Indices::from(shape).iter_in(order);
                        let mut items = ZipIntoIter {
                            iters: ($($p.into_items(order),)+),
                        };
                        for owned in indices {
                            let Some(item) = items.next() else {
                                break;
                            };
                            match f(init, owned.borrow(), item) {
                                ControlFlow::Continue(next) => init = next,
                                ControlFlow::Break(done) => return ControlFlow::Break(done),
                            }
                        }
                        ControlFlow::Continue(init)
                    }
                }
            }
        }

        // SAFETY: `Indices::iter_in` visits every coordinate in `0..shape` exactly once.
        unsafe impl<$($P: Producer),+> TrustedNdIter for ZipOrdIter<($($P,)+)>
        where
            P0::Shape: IndexOwned + Clone,
            Indices<P0::Shape>: From<P0::Shape> + IterInOrder<P0::Shape>,
            IndicesIter<P0::Shape>: Iterator<Item = <P0::Shape as IndexOwned>::OwnedIndex>,
            <P0::Shape as IndexOwned>::OwnedIndex: Borrow<<P0::Shape as IndexSpace>::Index>,
        {
        }

        impl<$($P: Producer),+> OrderedNdIter for ZipOrdIter<($($P,)+)>
        where
            P0::Shape: IndexOwned + Clone,
            Indices<P0::Shape>: From<P0::Shape> + IterInOrder<P0::Shape>,
            IndicesIter<P0::Shape>: Iterator<Item = <P0::Shape as IndexOwned>::OwnedIndex>,
            <P0::Shape as IndexOwned>::OwnedIndex: Borrow<<P0::Shape as IndexSpace>::Index>,
        {
            #[inline]
            fn order(&self) -> Order {
                self.order
            }
        }

        impl<$($P: SplitProducer),+> SplitNdIter for ZipOrdIter<($($P,)+)>
        where
            P0::Shape: IndexOwned + Clone,
            Indices<P0::Shape>: From<P0::Shape> + IterInOrder<P0::Shape>,
            IndicesIter<P0::Shape>: Iterator<Item = <P0::Shape as IndexOwned>::OwnedIndex>,
            <P0::Shape as IndexOwned>::OwnedIndex: Borrow<<P0::Shape as IndexSpace>::Index>,
        {
            #[inline]
            fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
                let ($($p,)+) = self.producers;
                $(let ($l, $r) = $p.split_at(axis, index)?;)+
                Some((
                    Self {
                        producers: ($($l,)+),
                        order: self.order,
                    },
                    Self {
                        producers: ($($r,)+),
                        order: self.order,
                    },
                ))
            }
        }

        impl<$($P: Producer),+> NdIter for ZipUnordIter<($($P,)+)>
        where
            P0::Shape: IndexOwned + Clone,
            Indices<P0::Shape>: From<P0::Shape> + IterInOrder<P0::Shape>,
            IndicesIter<P0::Shape>: Iterator<Item = <P0::Shape as IndexOwned>::OwnedIndex>,
            <P0::Shape as IndexOwned>::OwnedIndex: Borrow<<P0::Shape as IndexSpace>::Index>,
        {
            type Item = ($($P::Item,)+);
            type Shape = P0::Shape;

            #[inline]
            fn shape(&self) -> &Self::Shape {
                self.producers.0.shape()
            }

            #[inline]
            fn fold<B, F>(self, init: B, mut f: F) -> B
            where
                F: FnMut(B, Self::Item) -> B,
            {
                let zip_iter = ZipIter {
                    producers: self.producers,
                    order: None,
                };
                zip_iter.fold(init, |acc, $($p),+| f(acc, ($($p,)+)))
            }

            #[inline]
            fn try_fold_indexed<B, F>(self, mut init: B, mut f: F) -> ControlFlow<B, B>
            where
                F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
            {
                let ($($p,)+) = self.producers;
                let allow_coalesce = const { $($P::CAN_COALESCE)&&+ };
                let shape = first_ident!($($p),+).shape().clone();
                match ZipPlan::<$k>::build(&shape, false, None, |axis| {
                    Some([$($p.axis_stride(axis)?),+])
                }) {
                    Some(plan) => {
                        if allow_coalesce {
                            $(let $c = $p.into_cursor();)+
                            plan.try_run_indexed(&shape, init, |acc, idx, offsets| {
                                $(
                                    let mut $p = $c.clone();
                                    let offset = offsets.get($i).copied().unwrap_or(0);
                                    unsafe { $P::advance_cursor(&mut $p, offset) };
                                    let $p = unsafe { $P::read_cursor($p) };
                                )+
                                f(acc, idx, ($($p,)+))
                            })
                        } else {
                            zip_try_fold_indexed_lockstep!(plan, &shape, init, f; $(($P, $p, $c, $i)),+)
                        }
                    }
                    None => {
                        let indices = Indices::from(shape).iter_in(Order::RowMajor);
                        let mut items = ZipIntoIter {
                            iters: ($($p.into_items(Order::RowMajor),)+),
                        };
                        for owned in indices {
                            let Some(item) = items.next() else {
                                break;
                            };
                            match f(init, owned.borrow(), item) {
                                ControlFlow::Continue(next) => init = next,
                                ControlFlow::Break(done) => return ControlFlow::Break(done),
                            }
                        }
                        ControlFlow::Continue(init)
                    }
                }
            }
        }

        // SAFETY: `Indices::iter_in` visits every coordinate in `0..shape` exactly once.
        unsafe impl<$($P: Producer),+> TrustedNdIter for ZipUnordIter<($($P,)+)>
        where
            P0::Shape: IndexOwned + Clone,
            Indices<P0::Shape>: From<P0::Shape> + IterInOrder<P0::Shape>,
            IndicesIter<P0::Shape>: Iterator<Item = <P0::Shape as IndexOwned>::OwnedIndex>,
            <P0::Shape as IndexOwned>::OwnedIndex: Borrow<<P0::Shape as IndexSpace>::Index>,
        {
        }

        impl<$($P: SplitProducer),+> SplitNdIter for ZipUnordIter<($($P,)+)>
        where
            P0::Shape: IndexOwned + Clone,
            Indices<P0::Shape>: From<P0::Shape> + IterInOrder<P0::Shape>,
            IndicesIter<P0::Shape>: Iterator<Item = <P0::Shape as IndexOwned>::OwnedIndex>,
            <P0::Shape as IndexOwned>::OwnedIndex: Borrow<<P0::Shape as IndexSpace>::Index>,
        {
            #[inline]
            fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
                let ($($p,)+) = self.producers;
                $(let ($l, $r) = $p.split_at(axis, index)?;)+
                Some((
                    Self {
                        producers: ($($l,)+),
                    },
                    Self {
                        producers: ($($r,)+),
                    },
                ))
            }
        }

        impl<$($P: Producer),+> IntoNdIter for Zip<($($P,)+)>
        where
            P0::Shape: IndexOwned + Clone,
            Indices<P0::Shape>: From<P0::Shape> + IterInOrder<P0::Shape>,
            IndicesIter<P0::Shape>: Iterator<Item = <P0::Shape as IndexOwned>::OwnedIndex>,
            <P0::Shape as IndexOwned>::OwnedIndex: Borrow<<P0::Shape as IndexSpace>::Index>,
        {
            type Item = ($($P::Item,)+);
            type Shape = P0::Shape;
            type Ord = ZipOrdIter<($($P,)+)>;
            type Unord = ZipUnordIter<($($P,)+)>;

            #[inline]
            fn into_iter_ord(self, order: Order) -> Self::Ord {
                ZipOrdIter {
                    producers: self.producers,
                    order,
                }
            }

            #[inline]
            fn into_iter_unord(self) -> Self::Unord {
                ZipUnordIter {
                    producers: self.producers,
                }
            }
        }
    };
}

macro_rules! impl_zip_and {
    ($($P:ident : $p:ident),+ => $Q:ident) => {
        impl<$($P: Producer),+> Zip<($($P,)+)> {
            pub fn try_and<$Q: Producer>(self, next: $Q) -> Result<Zip<($($P,)+ $Q,)>, ZipError> {
                if !shapes_equal(self.producers.0.shape(), next.shape()) {
                    return Err(ZipError::ShapeMismatch);
                }
                let ($($p,)+) = self.producers;
                Ok(Zip {
                    producers: ($($p,)+ next,),
                })
            }

            #[track_caller]
            pub fn and<$Q: Producer>(self, next: $Q) -> Zip<($($P,)+ $Q,)> {
                if !shapes_equal(self.producers.0.shape(), next.shape()) {
                    panic_zip_shape_mismatch(self.producers.0.shape(), next.shape());
                }
                let ($($p,)+) = self.producers;
                Zip {
                    producers: ($($p,)+ next,),
                }
            }
        }
    };
}

impl_zip_arity!(1; (P0, p0, c0, l0, r0, 0));
impl_zip_arity!(2; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1));
impl_zip_arity!(3; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1), (P2, p2, c2, l2, r2, 2));
impl_zip_arity!(4; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1), (P2, p2, c2, l2, r2, 2), (P3, p3, c3, l3, r3, 3));
impl_zip_arity!(5; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1), (P2, p2, c2, l2, r2, 2), (P3, p3, c3, l3, r3, 3), (P4, p4, c4, l4, r4, 4));
impl_zip_arity!(6; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1), (P2, p2, c2, l2, r2, 2), (P3, p3, c3, l3, r3, 3), (P4, p4, c4, l4, r4, 4), (P5, p5, c5, l5, r5, 5));
impl_zip_arity!(7; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1), (P2, p2, c2, l2, r2, 2), (P3, p3, c3, l3, r3, 3), (P4, p4, c4, l4, r4, 4), (P5, p5, c5, l5, r5, 5), (P6, p6, c6, l6, r6, 6));
impl_zip_arity!(8; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1), (P2, p2, c2, l2, r2, 2), (P3, p3, c3, l3, r3, 3), (P4, p4, c4, l4, r4, 4), (P5, p5, c5, l5, r5, 5), (P6, p6, c6, l6, r6, 6), (P7, p7, c7, l7, r7, 7));
impl_zip_arity!(9; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1), (P2, p2, c2, l2, r2, 2), (P3, p3, c3, l3, r3, 3), (P4, p4, c4, l4, r4, 4), (P5, p5, c5, l5, r5, 5), (P6, p6, c6, l6, r6, 6), (P7, p7, c7, l7, r7, 7), (P8, p8, c8, l8, r8, 8));
impl_zip_arity!(10; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1), (P2, p2, c2, l2, r2, 2), (P3, p3, c3, l3, r3, 3), (P4, p4, c4, l4, r4, 4), (P5, p5, c5, l5, r5, 5), (P6, p6, c6, l6, r6, 6), (P7, p7, c7, l7, r7, 7), (P8, p8, c8, l8, r8, 8), (P9, p9, c9, l9, r9, 9));
impl_zip_arity!(11; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1), (P2, p2, c2, l2, r2, 2), (P3, p3, c3, l3, r3, 3), (P4, p4, c4, l4, r4, 4), (P5, p5, c5, l5, r5, 5), (P6, p6, c6, l6, r6, 6), (P7, p7, c7, l7, r7, 7), (P8, p8, c8, l8, r8, 8), (P9, p9, c9, l9, r9, 9), (P10, p10, c10, l10, r10, 10));
impl_zip_arity!(12; (P0, p0, c0, l0, r0, 0), (P1, p1, c1, l1, r1, 1), (P2, p2, c2, l2, r2, 2), (P3, p3, c3, l3, r3, 3), (P4, p4, c4, l4, r4, 4), (P5, p5, c5, l5, r5, 5), (P6, p6, c6, l6, r6, 6), (P7, p7, c7, l7, r7, 7), (P8, p8, c8, l8, r8, 8), (P9, p9, c9, l9, r9, 9), (P10, p10, c10, l10, r10, 10), (P11, p11, c11, l11, r11, 11));

impl_zip_and!(P0: p0 => P1);
impl_zip_and!(P0: p0, P1: p1 => P2);
impl_zip_and!(P0: p0, P1: p1, P2: p2 => P3);
impl_zip_and!(P0: p0, P1: p1, P2: p2, P3: p3 => P4);
impl_zip_and!(P0: p0, P1: p1, P2: p2, P3: p3, P4: p4 => P5);
impl_zip_and!(P0: p0, P1: p1, P2: p2, P3: p3, P4: p4, P5: p5 => P6);
impl_zip_and!(P0: p0, P1: p1, P2: p2, P3: p3, P4: p4, P5: p5, P6: p6 => P7);
impl_zip_and!(P0: p0, P1: p1, P2: p2, P3: p3, P4: p4, P5: p5, P6: p6, P7: p7 => P8);
impl_zip_and!(P0: p0, P1: p1, P2: p2, P3: p3, P4: p4, P5: p5, P6: p6, P7: p7, P8: p8 => P9);
impl_zip_and!(P0: p0, P1: p1, P2: p2, P3: p3, P4: p4, P5: p5, P6: p6, P7: p7, P8: p8, P9: p9 => P10);
impl_zip_and!(P0: p0, P1: p1, P2: p2, P3: p3, P4: p4, P5: p5, P6: p6, P7: p7, P8: p8, P9: p9, P10: p10 => P11);

struct ShapeDisplay<'a, S: Shape + ?Sized>(&'a S);

impl<S: Shape + ?Sized> fmt::Display for ShapeDisplay<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, len) in self.0.iter_lens().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{len}")?;
        }
        f.write_str("]")
    }
}

#[cold]
#[inline(never)]
#[track_caller]
#[expect(clippy::panic, reason = "panicking shorthand helper")]
fn panic_zip_shape_mismatch<S0: Shape + ?Sized, S1: Shape + ?Sized>(
    expected: &S0,
    actual: &S1,
) -> ! {
    panic!(
        "zip producer shape mismatch: expected {}, got {}",
        ShapeDisplay(expected),
        ShapeDisplay(actual),
    );
}

#[cold]
#[inline(never)]
#[track_caller]
#[expect(clippy::panic, reason = "panicking shorthand helper")]
fn panic_zip_split_at(axis: usize, index: usize, ndim: usize, axis_len: Option<usize>) -> ! {
    if let Some(len) = axis_len {
        panic!("split_at index {index} out of bounds for axis {axis} of length {len}");
    }
    panic!("split_at axis {axis} out of bounds for zip of rank {ndim}");
}

#[cfg(kani)]
mod kani_proofs {
    use nd_core::{ArrayView, ArrayViewMut};
    use nd_layout::{Indices, IterInOrder, LaneLayout, Order, ShapeN};

    use crate::Zip;

    #[kani::proof]
    #[kani::unwind(3)]
    fn zip_two_lanes_mut_stays_in_bounds() {
        let mut dst = [0_u8; 2];
        let src = [1_u8, 2];
        let len: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        kani::assume(len <= 2);
        kani::assume((-2..=2).contains(&s0));
        kani::assume((-2..=2).contains(&s1));
        let Some(l0) = LaneLayout::try_new(len, s0) else {
            return;
        };
        let Some(l1) = LaneLayout::try_new(len, s1) else {
            return;
        };
        let Some(v0) = ArrayViewMut::try_from_slice(&mut dst, l0, 0) else {
            return;
        };
        let Some(v1) = ArrayView::try_from_slice(&src, l1, 0) else {
            return;
        };
        let Ok(zip) = Zip::from(v0).try_and(v1) else {
            return;
        };
        zip.iter_ord(Order::RowMajor).for_each(|d, s| *d = *s);
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn zip_indices_split_preserves_global_coords() {
        let rows: usize = kani::any();
        let cols: usize = kani::any();
        let split: usize = kani::any();
        kani::assume(rows <= 2);
        kani::assume(cols <= 2);
        kani::assume(split <= rows);

        let shape = ShapeN::new([rows, cols]);
        let Some((left, right)) = Indices::new(shape).split_at(0, split) else {
            return;
        };
        let mut count = 0_usize;
        for [r, c] in IterInOrder::iter_in(left, Order::RowMajor) {
            assert!(r < split);
            assert!(c < cols);
            count += 1;
        }
        for [r, c] in IterInOrder::iter_in(right, Order::RowMajor) {
            assert!(r >= split && r < rows);
            assert!(c < cols);
            count += 1;
        }
        assert_eq!(count, rows * cols);
    }

    #[kani::proof]
    #[kani::unwind(3)]
    fn zip_indices_lockstep_mut_stays_in_bounds() {
        let mut dst = [0_u8; 2];
        let len: usize = kani::any();
        let stride: isize = kani::any();
        kani::assume(len <= 2);
        kani::assume((-2..=2).contains(&stride));
        let Some(layout) = LaneLayout::try_new(len, stride) else {
            return;
        };
        let Some(view) = ArrayViewMut::try_from_slice(&mut dst, layout, 0) else {
            return;
        };
        let Ok(zip) = Zip::from(Indices::new(ShapeN::new([len]))).try_and(view) else {
            return;
        };
        let mut visited = 0_usize;
        zip.iter_ord(Order::RowMajor).for_each(|[idx], d| {
            assert!(idx < len);
            *d = idx as u8;
            visited += 1;
        });
        assert_eq!(visited, len);
    }

    #[kani::proof]
    #[kani::unwind(3)]
    fn zip_tile_iter_mut_lanes_stays_in_bounds() {
        let mut dst = [0_u8; 4];
        let src = [1_u8, 2, 3, 4];
        let len: usize = kani::any();
        kani::assume(len <= 2);
        let Some(outer) = LaneLayout::try_new(len, 2) else {
            return;
        };
        let Some(inner) = LaneLayout::try_new(2, 1) else {
            return;
        };
        let Some(dst_view) = ArrayViewMut::try_from_slice(&mut dst, outer, 0) else {
            return;
        };
        let Some(src_view) = ArrayView::try_from_slice(&src, outer, 0) else {
            return;
        };
        let (dst_cursor, dst_outer) = dst_view.into_parts();
        let (src_cursor, src_outer) = src_view.into_parts();
        let dst_tiles = unsafe { nd_core::TilesMut::from_raw_parts(dst_cursor, dst_outer, inner) };
        let src_tiles = unsafe { nd_core::Tiles::from_raw_parts(src_cursor, src_outer, inner) };
        let Ok(zip) = Zip::from(dst_tiles).try_and(src_tiles) else {
            return;
        };
        zip.iter_ord(Order::RowMajor)
            .for_each(|mut d_lane, s_lane| {
                if let (Some(d0), Some(s0)) = (d_lane.get_mut(&[0]), s_lane.get(&[0])) {
                    *d0 = *s0;
                }
                if let (Some(d1), Some(s1)) = (d_lane.get_mut(&[1]), s_lane.get(&[1])) {
                    *d1 = *s1;
                }
            });
    }
}
