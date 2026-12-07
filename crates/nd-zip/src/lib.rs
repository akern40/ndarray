#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use core::fmt;

use nd_core::{ArrayView, ArrayViewMut};
use nd_layout::{IndexSpace, LaneLayout, Layout, Shape, SplitAt};
use nd_storage::{Cursor, CursorMut};
use nd_strided::{Strided, StridedLayout, Strides};

const INLINE_CAP: usize = 12;

pub unsafe trait Producer: Sized {
    type Item;
    type Shape: Shape;
    type Cursor: Copy;

    #[must_use]
    fn shape(&self) -> &Self::Shape;

    #[must_use]
    fn axis_stride(&self, axis: usize) -> Option<isize>;

    #[must_use]
    fn is_mutable(&self) -> bool {
        false
    }

    #[must_use]
    fn is_unique(&self) -> bool {
        true
    }

    #[must_use]
    fn into_cursor(self) -> Self::Cursor;

    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize);

    unsafe fn read_cursor(cursor: Self::Cursor) -> Self::Item;

    #[must_use]
    fn split_at(self, _axis: usize, _index: usize) -> Option<(Self, Self)> {
        None
    }
}

unsafe impl<'a, C, Sh, St> Producer for ArrayView<'a, C, StridedLayout<Sh, St>>
where
    C: Cursor + 'a,
    StridedLayout<Sh, St>: Strided<Shape = Sh> + SplitAt<Part = StridedLayout<Sh, St>>,
    Sh: Shape,
    St: Strides<NDim = Sh::NDim>,
{
    type Item = C::Item<'a>;
    type Shape = Sh;
    type Cursor = C;

    fn shape(&self) -> &Self::Shape {
        self.layout().shape()
    }

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.layout().strides().axis_stride(axis)
    }

    fn is_unique(&self) -> bool {
        self.layout().is_unique()
    }

    fn into_cursor(self) -> Self::Cursor {
        self.into_parts().0
    }

    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize) {
        unsafe { cursor.advance(offset) };
    }

    unsafe fn read_cursor(cursor: Self::Cursor) -> Self::Item {
        unsafe { cursor.read() }
    }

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

unsafe impl<'a, C, Sh, St> Producer for ArrayViewMut<'a, C, StridedLayout<Sh, St>>
where
    C: CursorMut + 'a,
    StridedLayout<Sh, St>: Strided<Shape = Sh> + SplitAt<Part = StridedLayout<Sh, St>>,
    Sh: Shape,
    St: Strides<NDim = Sh::NDim>,
{
    type Item = C::ItemMut<'a>;
    type Shape = Sh;
    type Cursor = C;

    fn shape(&self) -> &Self::Shape {
        self.layout().shape()
    }

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.layout().strides().axis_stride(axis)
    }

    fn is_mutable(&self) -> bool {
        true
    }

    fn is_unique(&self) -> bool {
        self.layout().is_unique()
    }

    fn into_cursor(self) -> Self::Cursor {
        self.into_parts().0
    }

    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize) {
        unsafe { cursor.advance(offset) };
    }

    unsafe fn read_cursor(mut cursor: Self::Cursor) -> Self::Item {
        unsafe { cursor.read_mut() }
    }

    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        if !self.layout().is_unique() {
            return None;
        }
        let (cursor, layout) = self.into_parts();
        let (left_layout, right_layout, delta) = layout.split_at(axis, index)?.into_parts();
        let mut right_cursor = cursor;
        unsafe { right_cursor.advance(delta) };
        let left = unsafe { ArrayViewMut::from_raw_parts(cursor, left_layout) };
        let right = unsafe { ArrayViewMut::from_raw_parts(right_cursor, right_layout) };
        Some((left, right))
    }
}

unsafe impl<'a, C: Cursor + 'a> Producer for ArrayView<'a, C, LaneLayout> {
    type Item = C::Item<'a>;
    type Shape = <LaneLayout as IndexSpace>::Shape;
    type Cursor = C;

    fn shape(&self) -> &Self::Shape {
        self.layout().shape()
    }

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        (axis == 0).then_some(self.layout().stride())
    }

    fn is_unique(&self) -> bool {
        self.layout().is_unique()
    }

    fn into_cursor(self) -> Self::Cursor {
        self.into_parts().0
    }

    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize) {
        unsafe { cursor.advance(offset) };
    }

    unsafe fn read_cursor(cursor: Self::Cursor) -> Self::Item {
        unsafe { cursor.read() }
    }
}

unsafe impl<'a, C: CursorMut + 'a> Producer for ArrayViewMut<'a, C, LaneLayout> {
    type Item = C::ItemMut<'a>;
    type Shape = <LaneLayout as IndexSpace>::Shape;
    type Cursor = C;

    fn shape(&self) -> &Self::Shape {
        self.layout().shape()
    }

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        (axis == 0).then_some(self.layout().stride())
    }

    fn is_mutable(&self) -> bool {
        true
    }

    fn is_unique(&self) -> bool {
        self.layout().is_unique()
    }

    fn into_cursor(self) -> Self::Cursor {
        self.into_parts().0
    }

    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize) {
        unsafe { cursor.advance(offset) };
    }

    unsafe fn read_cursor(mut cursor: Self::Cursor) -> Self::Item {
        unsafe { cursor.read_mut() }
    }
}

#[derive(Clone, Copy, Debug)]
struct LockstepAxis<const K: usize> {
    len: usize,
    strides: [isize; K],
}

enum LockstepAxes<const K: usize> {
    Inline {
        buf: [LockstepAxis<K>; INLINE_CAP],
        len: usize,
    },
    #[cfg(feature = "alloc")]
    Heap(Vec<LockstepAxis<K>>),
}

impl<const K: usize> LockstepAxes<K> {
    fn new(capacity: usize) -> Self {
        #[cfg(feature = "alloc")]
        if capacity > INLINE_CAP {
            return Self::Heap(Vec::with_capacity(capacity));
        }
        let _ = capacity;
        Self::Inline {
            buf: [LockstepAxis {
                len: 0,
                strides: [0; K],
            }; INLINE_CAP],
            len: 0,
        }
    }

    fn push(&mut self, axis: LockstepAxis<K>) -> bool {
        match self {
            Self::Inline { buf, len } => {
                if let Some(slot) = buf.get_mut(*len) {
                    *slot = axis;
                    *len += 1;
                    true
                } else {
                    #[cfg(feature = "alloc")]
                    {
                        let mut heap = Vec::with_capacity(INLINE_CAP + 1);
                        if let Some(prefix) = buf.get(..*len) {
                            heap.extend_from_slice(prefix);
                        }
                        heap.push(axis);
                        *self = Self::Heap(heap);
                        true
                    }
                    #[cfg(not(feature = "alloc"))]
                    {
                        false
                    }
                }
            }
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => {
                vec.push(axis);
                true
            }
        }
    }

    fn as_slice(&self) -> &[LockstepAxis<K>] {
        match self {
            Self::Inline { buf, len } => buf.get(..*len).unwrap_or(&[]),
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [LockstepAxis<K>] {
        match self {
            Self::Inline { buf, len } => buf.get_mut(..*len).unwrap_or(&mut []),
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }

    fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Inline { len, .. } => {
                if new_len < *len {
                    *len = new_len;
                }
            }
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.truncate(new_len),
        }
    }
}

fn shapes_equal<S1: Shape, S2: Shape>(a: &S1, b: &S2) -> bool {
    a.ndim() == b.ndim() && a.iter_lens().eq(b.iter_lens())
}

fn build_lockstep_axes<const K: usize, S: Shape>(
    shape: &S,
    stride_fn: impl Fn(usize) -> [isize; K],
) -> Option<LockstepAxes<K>> {
    let ndim = shape.ndim();
    let mut axes = LockstepAxes::new(ndim);
    let mut is_empty = false;

    for (axis_idx, len) in shape.iter_lens().enumerate() {
        if len == 0 {
            is_empty = true;
            break;
        }
        if len == 1 {
            continue;
        }
        let strides = stride_fn(axis_idx);
        if !axes.push(LockstepAxis { len, strides }) {
            return None;
        }
    }

    if is_empty {
        axes.truncate(0);
        return Some(axes);
    }

    if axes.as_slice().is_empty() {
        let _ = axes.push(LockstepAxis {
            len: 1,
            strides: [0; K],
        });
        return Some(axes);
    }

    let slice = axes.as_mut_slice();
    let mut write = 0_usize;
    for read in 1..slice.len() {
        let Some(&outer) = slice.get(write) else {
            break;
        };
        let Some(&inner) = slice.get(read) else {
            break;
        };
        let can_coalesce = isize::try_from(inner.len).is_ok_and(|inner_len| {
            inner
                .strides
                .iter()
                .zip(outer.strides.iter())
                .all(|(&in_s, &out_s)| in_s.checked_mul(inner_len).is_some_and(|exp| exp == out_s))
        });
        if can_coalesce && let Some(merged_len) = outer.len.checked_mul(inner.len) {
            if let Some(slot) = slice.get_mut(write) {
                *slot = LockstepAxis {
                    len: merged_len,
                    strides: inner.strides,
                };
            }
        } else {
            write += 1;
            if let Some(slot) = slice.get_mut(write) {
                *slot = inner;
            }
        }
    }
    axes.truncate(write + 1);
    Some(axes)
}

pub struct Zip<P> {
    producers: P,
}

impl<P: fmt::Debug> fmt::Debug for Zip<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Zip")
            .field("producers", &self.producers)
            .finish()
    }
}

impl<P1: Producer> Zip<(P1,)> {
    #[must_use]
    pub fn try_from(p1: P1) -> Option<Self> {
        if p1.is_mutable() && !p1.is_unique() {
            return None;
        }
        Some(Self { producers: (p1,) })
    }

    #[must_use]
    pub fn try_and<P2: Producer>(self, p2: P2) -> Option<Zip<(P1, P2)>> {
        if p2.is_mutable() && !p2.is_unique() {
            return None;
        }
        if !shapes_equal(self.producers.0.shape(), p2.shape()) {
            return None;
        }
        Some(Zip {
            producers: (self.producers.0, p2),
        })
    }

    #[must_use]
    pub fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (l1, r1) = self.producers.0.split_at(axis, index)?;
        Some((Self { producers: (l1,) }, Self { producers: (r1,) }))
    }

    pub fn for_each<F>(self, mut f: F)
    where
        F: FnMut(P1::Item),
    {
        let () = self.fold((), |(), a| f(a));
    }

    #[must_use]
    pub fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, P1::Item) -> B,
    {
        let p1 = self.producers.0;
        let Some(axes) =
            build_lockstep_axes::<1, _>(p1.shape(), |axis| [p1.axis_stride(axis).unwrap_or(0)])
        else {
            return init;
        };
        let c1 = p1.into_cursor();
        fold_lockstep_1::<P1, B, F>(axes.as_slice(), c1, init, &mut f)
    }
}

fn fold_lockstep_1<P1: Producer, B, F>(
    axes: &[LockstepAxis<1>],
    mut c1: P1::Cursor,
    mut acc: B,
    f: &mut F,
) -> B
where
    F: FnMut(B, P1::Item) -> B,
{
    let Some((first, rest)) = axes.split_first() else {
        return acc;
    };
    if rest.is_empty() {
        let s1 = first.strides[0];
        for _ in 0..first.len {
            let v1 = unsafe { P1::read_cursor(c1) };
            acc = f(acc, v1);
            unsafe { P1::advance_cursor(&mut c1, s1) };
        }
        return acc;
    }
    let s1 = first.strides[0];
    for _ in 0..first.len {
        acc = fold_lockstep_1::<P1, B, F>(rest, c1, acc, f);
        unsafe { P1::advance_cursor(&mut c1, s1) };
    }
    acc
}

impl<P1: Producer, P2: Producer> Zip<(P1, P2)> {
    #[must_use]
    pub fn try_and<P3: Producer>(self, p3: P3) -> Option<Zip<(P1, P2, P3)>> {
        if p3.is_mutable() && !p3.is_unique() {
            return None;
        }
        if !shapes_equal(self.producers.0.shape(), p3.shape()) {
            return None;
        }
        Some(Zip {
            producers: (self.producers.0, self.producers.1, p3),
        })
    }

    #[must_use]
    pub fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (l1, r1) = self.producers.0.split_at(axis, index)?;
        let (l2, r2) = self.producers.1.split_at(axis, index)?;
        Some((
            Self {
                producers: (l1, l2),
            },
            Self {
                producers: (r1, r2),
            },
        ))
    }

    pub fn for_each<F>(self, mut f: F)
    where
        F: FnMut(P1::Item, P2::Item),
    {
        let () = self.fold((), |(), a, b| f(a, b));
    }

    #[must_use]
    pub fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, P1::Item, P2::Item) -> B,
    {
        let (p1, p2) = self.producers;
        let Some(axes) = build_lockstep_axes::<2, _>(p1.shape(), |axis| {
            [
                p1.axis_stride(axis).unwrap_or(0),
                p2.axis_stride(axis).unwrap_or(0),
            ]
        }) else {
            return init;
        };
        let c1 = p1.into_cursor();
        let c2 = p2.into_cursor();
        fold_lockstep_2::<P1, P2, B, F>(axes.as_slice(), c1, c2, init, &mut f)
    }
}

fn fold_lockstep_2<P1: Producer, P2: Producer, B, F>(
    axes: &[LockstepAxis<2>],
    mut c1: P1::Cursor,
    mut c2: P2::Cursor,
    mut acc: B,
    f: &mut F,
) -> B
where
    F: FnMut(B, P1::Item, P2::Item) -> B,
{
    let Some((first, rest)) = axes.split_first() else {
        return acc;
    };
    let [s1, s2] = first.strides;
    if rest.is_empty() {
        for _ in 0..first.len {
            let v1 = unsafe { P1::read_cursor(c1) };
            let v2 = unsafe { P2::read_cursor(c2) };
            acc = f(acc, v1, v2);
            unsafe { P1::advance_cursor(&mut c1, s1) };
            unsafe { P2::advance_cursor(&mut c2, s2) };
        }
        return acc;
    }
    for _ in 0..first.len {
        acc = fold_lockstep_2::<P1, P2, B, F>(rest, c1, c2, acc, f);
        unsafe { P1::advance_cursor(&mut c1, s1) };
        unsafe { P2::advance_cursor(&mut c2, s2) };
    }
    acc
}

impl<P1: Producer, P2: Producer, P3: Producer> Zip<(P1, P2, P3)> {
    #[must_use]
    pub fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (l1, r1) = self.producers.0.split_at(axis, index)?;
        let (l2, r2) = self.producers.1.split_at(axis, index)?;
        let (l3, r3) = self.producers.2.split_at(axis, index)?;
        Some((
            Self {
                producers: (l1, l2, l3),
            },
            Self {
                producers: (r1, r2, r3),
            },
        ))
    }

    pub fn for_each<F>(self, mut f: F)
    where
        F: FnMut(P1::Item, P2::Item, P3::Item),
    {
        let () = self.fold((), |(), a, b, c| f(a, b, c));
    }

    #[must_use]
    pub fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, P1::Item, P2::Item, P3::Item) -> B,
    {
        let (p1, p2, p3) = self.producers;
        let Some(axes) = build_lockstep_axes::<3, _>(p1.shape(), |axis| {
            [
                p1.axis_stride(axis).unwrap_or(0),
                p2.axis_stride(axis).unwrap_or(0),
                p3.axis_stride(axis).unwrap_or(0),
            ]
        }) else {
            return init;
        };
        let c1 = p1.into_cursor();
        let c2 = p2.into_cursor();
        let c3 = p3.into_cursor();
        fold_lockstep_3::<P1, P2, P3, B, F>(axes.as_slice(), c1, c2, c3, init, &mut f)
    }
}

fn fold_lockstep_3<P1: Producer, P2: Producer, P3: Producer, B, F>(
    axes: &[LockstepAxis<3>],
    mut c1: P1::Cursor,
    mut c2: P2::Cursor,
    mut c3: P3::Cursor,
    mut acc: B,
    f: &mut F,
) -> B
where
    F: FnMut(B, P1::Item, P2::Item, P3::Item) -> B,
{
    let Some((first, rest)) = axes.split_first() else {
        return acc;
    };
    let [s1, s2, s3] = first.strides;
    if rest.is_empty() {
        for _ in 0..first.len {
            let v1 = unsafe { P1::read_cursor(c1) };
            let v2 = unsafe { P2::read_cursor(c2) };
            let v3 = unsafe { P3::read_cursor(c3) };
            acc = f(acc, v1, v2, v3);
            unsafe { P1::advance_cursor(&mut c1, s1) };
            unsafe { P2::advance_cursor(&mut c2, s2) };
            unsafe { P3::advance_cursor(&mut c3, s3) };
        }
        return acc;
    }
    for _ in 0..first.len {
        acc = fold_lockstep_3::<P1, P2, P3, B, F>(rest, c1, c2, c3, acc, f);
        unsafe { P1::advance_cursor(&mut c1, s1) };
        unsafe { P2::advance_cursor(&mut c2, s2) };
        unsafe { P3::advance_cursor(&mut c3, s3) };
    }
    acc
}
