#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use core::fmt;

use nd_core::{ArrayView, ArrayViewMut};
use nd_layout::{IndexSpace, Layout, Shape, SplitAt};
use nd_storage::{Cursor, CursorMut};

const INLINE_CAP: usize = 12;

pub unsafe trait Producer: Sized {
    type Item;
    type Shape: Shape;
    type Cursor: Copy;
    type IntoOffsets: Iterator<Item = isize>;

    #[must_use]
    fn shape(&self) -> &Self::Shape;

    #[must_use]
    fn axis_stride(&self, _axis: usize) -> Option<isize> {
        None
    }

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

    fn into_cursor_and_offsets(self) -> (Self::Cursor, Self::IntoOffsets);

    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize);

    unsafe fn read_cursor(cursor: Self::Cursor) -> Self::Item;
}

pub unsafe trait SplitProducer: Producer {
    #[must_use]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)>;
}

unsafe impl<'a, C, L> Producer for ArrayView<'a, C, L>
where
    C: Cursor + 'a,
    L: Layout,
{
    type Item = C::Item<'a>;
    type Shape = <L as IndexSpace>::Shape;
    type Cursor = C;
    type IntoOffsets = L::IntoOffsets;

    fn shape(&self) -> &Self::Shape {
        self.layout().shape()
    }

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.layout().axis_stride(axis)
    }

    fn is_unique(&self) -> bool {
        self.layout().is_unique()
    }

    fn into_cursor(self) -> Self::Cursor {
        self.into_parts().0
    }

    fn into_cursor_and_offsets(self) -> (Self::Cursor, Self::IntoOffsets) {
        let (cursor, layout) = self.into_parts();
        (cursor, layout.into_offsets())
    }

    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize) {
        unsafe { cursor.advance(offset) };
    }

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
    type IntoOffsets = L::IntoOffsets;

    fn shape(&self) -> &Self::Shape {
        self.layout().shape()
    }

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.layout().axis_stride(axis)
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

    fn into_cursor_and_offsets(self) -> (Self::Cursor, Self::IntoOffsets) {
        let (cursor, layout) = self.into_parts();
        (cursor, layout.into_offsets())
    }

    unsafe fn advance_cursor(cursor: &mut Self::Cursor, offset: isize) {
        unsafe { cursor.advance(offset) };
    }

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ZipError {
    ShapeMismatch,
    AliasedMutableProducer,
    UnsupportedRank,
    UnsupportedStrides,
}

impl fmt::Display for ZipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch => f.write_str("zip producer shapes do not match"),
            Self::AliasedMutableProducer => {
                f.write_str("mutable zip producer does not have unique offsets")
            }
            Self::UnsupportedRank => {
                f.write_str("zip rank exceeds inline capacity without alloc feature")
            }
            Self::UnsupportedStrides => {
                f.write_str("zip producer does not expose affine axis strides")
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ZipAxis<const K: usize> {
    len: usize,
    strides: [isize; K],
}

enum ZipAxesStorage<const K: usize> {
    Inline {
        buf: [ZipAxis<K>; INLINE_CAP],
        len: usize,
    },
    #[cfg(feature = "alloc")]
    Heap(Vec<ZipAxis<K>>),
}

impl<const K: usize> ZipAxesStorage<K> {
    fn new_empty() -> Self {
        Self::Inline {
            buf: [ZipAxis {
                len: 0,
                strides: [0; K],
            }; INLINE_CAP],
            len: 0,
        }
    }

    fn as_slice(&self) -> &[ZipAxis<K>] {
        match self {
            Self::Inline { buf, len } => buf.get(..*len).unwrap_or(&[]),
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [ZipAxis<K>] {
        match self {
            Self::Inline { buf, len } => buf.get_mut(..*len).unwrap_or(&mut []),
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }

    #[cfg(feature = "alloc")]
    fn push(&mut self, axis: ZipAxis<K>) {
        match self {
            Self::Inline { buf, len } => {
                if let Some(slot) = buf.get_mut(*len) {
                    *slot = axis;
                    *len += 1;
                } else {
                    let mut vec = Vec::with_capacity(*len + 1);
                    vec.extend_from_slice(buf.as_slice());
                    vec.push(axis);
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => vec.push(axis),
        }
    }

    #[cfg(not(feature = "alloc"))]
    fn push(&mut self, axis: ZipAxis<K>) -> Result<(), ZipError> {
        let Self::Inline { buf, len } = self;
        if let Some(slot) = buf.get_mut(*len) {
            *slot = axis;
            *len += 1;
            Ok(())
        } else {
            Err(ZipError::UnsupportedRank)
        }
    }

    fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Inline { len, .. } => {
                *len = (*len).min(new_len);
            }
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.truncate(new_len),
        }
    }
}

struct ZipPlan<const K: usize> {
    empty: bool,
    axes: ZipAxesStorage<K>,
}

impl<const K: usize> ZipPlan<K> {
    fn build<Sh: Shape>(
        shape: &Sh,
        mut stride_at: impl FnMut(usize) -> Result<[isize; K], ZipError>,
    ) -> Result<Self, ZipError> {
        let rank = shape.ndim();
        let mut axes = ZipAxesStorage::new_empty();
        for axis in 0..rank {
            let len = shape.axis_len(axis).ok_or(ZipError::ShapeMismatch)?;
            if len == 0 {
                return Ok(Self {
                    empty: true,
                    axes: ZipAxesStorage::new_empty(),
                });
            }
            if len == 1 {
                continue;
            }
            let strides = stride_at(axis)?;
            #[cfg(feature = "alloc")]
            axes.push(ZipAxis { len, strides });
            #[cfg(not(feature = "alloc"))]
            axes.push(ZipAxis { len, strides })?;
        }
        coalesce_zip_axes(&mut axes);
        Ok(Self { empty: false, axes })
    }

    fn run<B>(&self, init: B, mut step: impl FnMut(B, [isize; K]) -> B) -> B {
        if self.empty {
            return init;
        }
        let axes = self.axes.as_slice();
        let Some((inner, outer)) = axes.split_last() else {
            return step(init, [0; K]);
        };
        if outer.is_empty() {
            let mut acc = init;
            let mut offsets = [0_isize; K];
            for _ in 0..inner.len {
                acc = step(acc, offsets);
                for k in 0..K {
                    if let (Some(off), Some(&stride)) = (offsets.get_mut(k), inner.strides.get(k)) {
                        *off = off.wrapping_add(stride);
                    }
                }
            }
            return acc;
        }
        #[cfg(feature = "alloc")]
        let mut coords = OuterCoords::new(outer.len());
        #[cfg(not(feature = "alloc"))]
        let Some(mut coords) = OuterCoords::new(outer.len()) else {
            return init;
        };
        let mut acc = init;
        let mut outer_offsets = [0_isize; K];
        loop {
            let mut offsets = outer_offsets;
            for _ in 0..inner.len {
                acc = step(acc, offsets);
                for k in 0..K {
                    if let (Some(off), Some(&stride)) = (offsets.get_mut(k), inner.strides.get(k)) {
                        *off = off.wrapping_add(stride);
                    }
                }
            }
            if !advance_outer(outer, coords.as_mut_slice(), &mut outer_offsets) {
                break;
            }
        }
        acc
    }
}

fn coalesce_zip_axes<const K: usize>(axes: &mut ZipAxesStorage<K>) {
    let slice = axes.as_mut_slice();
    if slice.len() <= 1 {
        return;
    }
    let mut write = 0_usize;
    let mut read = 1_usize;
    while read < slice.len() {
        let Some(&prev) = slice.get(write) else {
            break;
        };
        let Some(&curr) = slice.get(read) else {
            break;
        };
        let mut can_merge = true;
        if let Ok(curr_len_isize) = isize::try_from(curr.len) {
            for k in 0..K {
                let expected = curr
                    .strides
                    .get(k)
                    .and_then(|s| s.checked_mul(curr_len_isize));
                if expected != prev.strides.get(k).copied() {
                    can_merge = false;
                    break;
                }
            }
        } else {
            can_merge = false;
        }
        if can_merge && let Some(merged_len) = prev.len.checked_mul(curr.len) {
            if let Some(slot) = slice.get_mut(write) {
                *slot = ZipAxis {
                    len: merged_len,
                    strides: curr.strides,
                };
            }
        } else {
            write += 1;
            if let Some(slot) = slice.get_mut(write) {
                *slot = curr;
            }
        }
        read += 1;
    }
    axes.truncate(write + 1);
}

enum OuterCoords {
    Inline {
        buf: [usize; INLINE_CAP],
        len: usize,
    },
    #[cfg(feature = "alloc")]
    Heap(Vec<usize>),
}

impl OuterCoords {
    #[cfg(feature = "alloc")]
    fn new(len: usize) -> Self {
        if len <= INLINE_CAP {
            Self::Inline {
                buf: [0; INLINE_CAP],
                len,
            }
        } else {
            Self::Heap(alloc::vec![0; len])
        }
    }

    #[cfg(not(feature = "alloc"))]
    const fn new(len: usize) -> Option<Self> {
        if len <= INLINE_CAP {
            Some(Self::Inline {
                buf: [0; INLINE_CAP],
                len,
            })
        } else {
            None
        }
    }

    fn as_mut_slice(&mut self) -> &mut [usize] {
        match self {
            Self::Inline { buf, len } => buf.get_mut(..*len).unwrap_or(&mut []),
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

fn advance_outer<const K: usize>(
    outer: &[ZipAxis<K>],
    coords: &mut [usize],
    offsets: &mut [isize; K],
) -> bool {
    let mut axis = outer.len();
    while axis > 0 {
        axis -= 1;
        let Some(&ax) = outer.get(axis) else {
            return false;
        };
        let Some(coord) = coords.get_mut(axis) else {
            return false;
        };
        if *coord + 1 < ax.len {
            *coord += 1;
            recompute_outer_offsets(outer, coords, offsets);
            return true;
        }
        *coord = 0;
    }
    false
}

fn recompute_outer_offsets<const K: usize>(
    outer: &[ZipAxis<K>],
    coords: &[usize],
    offsets: &mut [isize; K],
) {
    *offsets = [0; K];
    for (ax, &coord) in outer.iter().zip(coords.iter()) {
        if coord == 0 {
            continue;
        }
        if let Ok(coord_isize) = isize::try_from(coord) {
            for k in 0..K {
                if let (Some(off), Some(&stride)) = (offsets.get_mut(k), ax.strides.get(k)) {
                    *off = off.wrapping_add(coord_isize.wrapping_mul(stride));
                }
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

fn check_producer<P: Producer>(producer: &P) -> Result<(), ZipError> {
    if producer.is_mutable() && !producer.is_unique() {
        return Err(ZipError::AliasedMutableProducer);
    }
    Ok(())
}

#[derive(Debug)]
pub struct Zip<P> {
    producers: P,
}

impl<P0: Producer> Zip<(P0,)> {
    pub fn try_from(p0: P0) -> Result<Self, ZipError> {
        check_producer(&p0)?;
        Ok(Self { producers: (p0,) })
    }
}

macro_rules! first_ident {
    ($first:ident $(, $rest:ident)*) => {
        $first
    };
}

macro_rules! impl_zip_arity {
    ($k:expr; $(($P:ident, $p:ident, $c:ident, $l:ident, $r:ident, $i:tt)),+) => {
        impl<$($P: Producer),+> Zip<($($P,)+)> {
            #[must_use]
            pub fn shape(&self) -> &P0::Shape {
                self.producers.0.shape()
            }

            pub fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)>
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

            pub fn for_each<F>(self, mut f: F) -> Result<(), ZipError>
            where
                F: FnMut($($P::Item),+),
            {
                self.fold((), |(), $($p),+| f($($p),+))
            }

            pub fn fold<B, F>(self, init: B, mut f: F) -> Result<B, ZipError>
            where
                F: FnMut(B, $($P::Item),+) -> B,
            {
                let ($($p,)+) = self.producers;
                match ZipPlan::<$k>::build(first_ident!($($p),+).shape(), |axis| {
                    Ok([$(
                        $p.axis_stride(axis).ok_or(ZipError::UnsupportedStrides)?
                    ),+])
                }) {
                    Ok(plan) => {
                        $(let $c = $p.into_cursor();)+
                        Ok(plan.run(init, |acc, offsets| {
                            $(
                                let mut $p = $c;
                                let offset = offsets.get($i).copied().unwrap_or(0);
                                unsafe { $P::advance_cursor(&mut $p, offset) };
                                let $p = unsafe { $P::read_cursor($p) };
                            )+
                            f(acc, $($p),+)
                        }))
                    }
                    Err(ZipError::UnsupportedStrides | ZipError::UnsupportedRank) => {
                        $(let ($c, mut $r) = $p.into_cursor_and_offsets();)+
                        let mut acc = init;
                        while let ($(Some($p),)+) = ($($r.next(),)+) {
                            $(
                                let mut $l = $c;
                                unsafe { $P::advance_cursor(&mut $l, $p) };
                                let $p = unsafe { $P::read_cursor($l) };
                            )+
                            acc = f(acc, $($p),+);
                        }
                        Ok(acc)
                    }
                    Err(err) => Err(err),
                }
            }
        }
    };
}

macro_rules! impl_zip_and {
    ($($P:ident : $p:ident),+ => $Q:ident) => {
        impl<$($P: Producer),+> Zip<($($P,)+)> {
            pub fn try_and<$Q: Producer>(self, next: $Q) -> Result<Zip<($($P,)+ $Q,)>, ZipError> {
                check_producer(&next)?;
                if !shapes_equal(self.producers.0.shape(), next.shape()) {
                    return Err(ZipError::ShapeMismatch);
                }
                let ($($p,)+) = self.producers;
                Ok(Zip {
                    producers: ($($p,)+ next,),
                })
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

#[cfg(kani)]
mod kani_proofs {
    use nd_core::{ArrayView, ArrayViewMut};
    use nd_layout::LaneLayout;

    use crate::Zip;

    #[kani::proof]
    #[kani::unwind(3)]
    fn zip_two_lanes_mut_stays_in_bounds() {
        let mut dst = [0_u8; 2];
        let src = [1_u8, 2];
        let len: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        let z0: usize = kani::any();
        let z1: usize = kani::any();
        kani::assume(len <= 2);
        kani::assume((-1..=1).contains(&s0) && (-1..=1).contains(&s1));
        kani::assume(z0 <= 2 && z1 <= 2);

        let Some(l0) = LaneLayout::try_new(len, s0) else {
            return;
        };
        let Some(l1) = LaneLayout::try_new(len, s1) else {
            return;
        };
        let Some(dst_view) = ArrayViewMut::try_from_slice(&mut dst, l0, z0) else {
            return;
        };
        let Some(src_view) = ArrayView::try_from_slice(&src, l1, z1) else {
            return;
        };

        let Ok(zip) = Zip::try_from(dst_view).and_then(|z| z.try_and(src_view)) else {
            return;
        };
        let res = zip.for_each(|out, &val| {
            *out = out.wrapping_add(val);
        });
        assert!(res.is_ok());
    }
}
