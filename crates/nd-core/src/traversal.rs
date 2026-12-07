use alloc::vec::Vec;
use core::fmt;
use core::mem::MaybeUninit;

use nd_layout::{AffineAxis, AffinePlan, AffineTraversal, Layout, Shape};
use nd_storage::Cursor;

use crate::ArrayRef;

pub(crate) fn plan_total_len(plan: &AffinePlan) -> Option<usize> {
    let axes = plan.axes();
    if axes.is_empty() {
        return Some(0);
    }
    let mut total = 1_usize;
    for axis in axes {
        let len = axis.len();
        if len == 0 {
            return Some(0);
        }
        total = total.checked_mul(len)?;
    }
    Some(total)
}

fn walk_outer_iter<C, F>(
    base: C,
    outer: &[AffineAxis],
    stack: &mut [(C, usize)],
    visit_inner: &mut F,
) where
    C: Cursor,
    F: FnMut(C),
{
    let depth = outer.len();
    let Some(top) = stack.get_mut(depth - 1) else {
        return;
    };
    *top = (base, 0);
    let mut level = depth - 1;

    loop {
        let Some(&(cursor, idx)) = stack.get(level) else {
            return;
        };
        let Some(axis) = outer.get(level) else {
            return;
        };

        if idx < axis.len() {
            let mut next_cursor = cursor;
            if idx != 0 {
                unsafe { next_cursor.advance(axis.stride()) };
            }
            if let Some(entry) = stack.get_mut(level) {
                *entry = (next_cursor, idx + 1);
            }
            if level == 0 {
                visit_inner(next_cursor);
            } else {
                level -= 1;
                if let Some(child) = stack.get_mut(level) {
                    *child = (next_cursor, 0);
                }
            }
            continue;
        }

        level += 1;
        if level == depth {
            break;
        }
    }
}

fn walk_outer<C, F>(base: C, outer: &[AffineAxis], visit_inner: &mut F)
where
    C: Cursor,
    F: FnMut(C),
{
    match outer {
        [] => visit_inner(base),
        [axis] => {
            let len = axis.len();
            let stride = axis.stride();
            let mut cursor = base;
            let mut i = 0_usize;
            loop {
                visit_inner(cursor);
                i += 1;
                if i == len {
                    break;
                }
                unsafe { cursor.advance(stride) };
            }
        }
        _ => {
            if outer.len() <= 12 {
                let mut stack = [(base, 0_usize); 12];
                walk_outer_iter(base, outer, &mut stack, visit_inner);
            } else {
                let mut stack = alloc::vec![(base, 0_usize); outer.len()];
                walk_outer_iter(base, outer, &mut stack, visit_inner);
            }
        }
    }
}

pub(crate) fn fold_axes<'a, C, B, F>(
    mut cursor: C,
    base_offset: isize,
    axes: &[AffineAxis],
    init: B,
    mut f: F,
) -> B
where
    C: Cursor + 'a,
    F: FnMut(B, C::Item<'a>) -> B,
{
    let Some((inner, outer)) = axes.split_first() else {
        return init;
    };
    if inner.is_empty() || outer.iter().any(|axis| axis.is_empty()) {
        return init;
    }

    if base_offset != 0 {
        unsafe { cursor.advance(base_offset) };
    }

    let inner_len = inner.len();
    let inner_stride = inner.stride();
    let mut acc = Some(init);

    walk_outer(cursor, outer, &mut |run_cursor| {
        if let Some(current) = acc.take() {
            acc = Some(unsafe { run_cursor.fold_run(inner_len, inner_stride, current, &mut f) });
        }
    });

    let Some(result) = acc else { unreachable!() };
    result
}

pub(crate) fn fold_plan<'a, C, B, F>(cursor: C, plan: &AffinePlan, init: B, f: F) -> B
where
    C: Cursor + 'a,
    F: FnMut(B, C::Item<'a>) -> B,
{
    fold_axes(cursor, plan.base_offset(), plan.axes(), init, f)
}

pub(crate) fn for_each_plan<'a, C, F>(cursor: C, plan: &AffinePlan, mut f: F)
where
    C: Cursor + 'a,
    F: FnMut(C::Item<'a>),
{
    fold_plan(cursor, plan, (), |(), elem| f(elem));
}

pub(crate) fn fold_fallback<'a, C, L, B, F>(array: &'a ArrayRef<C, L>, mut init: B, mut f: F) -> B
where
    C: Cursor,
    L: Layout,
    F: FnMut(B, C::Item<'a>) -> B,
{
    let base = array.cursor();
    for offset in array.layout().offsets() {
        let mut cursor = base;
        unsafe { cursor.advance(offset) };
        let item = unsafe { cursor.read() };
        init = f(init, item);
    }
    init
}

pub struct SliceWriter<'a, T> {
    buf: &'a mut [MaybeUninit<T>],
    written: usize,
}

impl<T> fmt::Debug for SliceWriter<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SliceWriter")
            .field("capacity", &self.buf.len())
            .field("written", &self.written)
            .finish()
    }
}

impl<'a, T> SliceWriter<'a, T> {
    fn new(buf: &'a mut [MaybeUninit<T>]) -> Self {
        Self { buf, written: 0 }
    }

    #[must_use]
    pub const fn written(&self) -> usize {
        self.written
    }

    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.buf.len() - self.written
    }

    pub fn push(&mut self, value: T) -> bool {
        let Some(slot) = self.buf.get_mut(self.written) else {
            return false;
        };
        slot.write(value);
        self.written += 1;
        true
    }

    pub fn write_mapped_slice<U, F>(&mut self, src: &[U], mut f: F) -> bool
    where
        F: FnMut(&U) -> T,
    {
        let Some(end) = self.written.checked_add(src.len()) else {
            return false;
        };
        let Some(dst) = self.buf.get_mut(self.written..end) else {
            return false;
        };
        for (slot, item) in dst.iter_mut().zip(src) {
            slot.write(f(item));
        }
        self.written = end;
        true
    }

    unsafe fn write_mapped_cursor<'b, C, F>(
        &mut self,
        cursor: C,
        len: usize,
        stride: isize,
        mut f: F,
    ) -> bool
    where
        C: Cursor + 'b,
        F: FnMut(C::Item<'b>) -> T,
    {
        let Some(end) = self.written.checked_add(len) else {
            return false;
        };
        let Some(dst) = self.buf.get_mut(self.written..end) else {
            return false;
        };
        let count = unsafe {
            cursor.fold_run(len, stride, 0_usize, |i, item| {
                let Some(slot) = dst.get_mut(i) else {
                    unreachable!();
                };
                slot.write(f(item));
                i + 1
            })
        };
        self.written += count;
        count == len
    }
}

pub trait FromArray<T> {
    fn from_exact<F>(len: usize, fill: F) -> Self
    where
        F: FnOnce(&mut SliceWriter<'_, T>);
}

impl<T> FromArray<T> for Vec<T> {
    fn from_exact<F>(len: usize, fill: F) -> Self
    where
        F: FnOnce(&mut SliceWriter<'_, T>),
    {
        let mut out = Self::with_capacity(len);
        let written = {
            let mut writer = SliceWriter::new(out.spare_capacity_mut());
            fill(&mut writer);
            writer.written()
        };
        unsafe {
            out.set_len(written);
        }
        out
    }
}

pub(crate) fn collect_mapped_array<'a, C, L, U, Out, F>(array: &'a ArrayRef<C, L>, mut f: F) -> Out
where
    C: Cursor,
    L: AffineTraversal,
    Out: FromArray<U>,
    F: FnMut(C::Item<'a>) -> U,
{
    if let Some(plan) = array.layout().ordered_plan()
        && let Some(total_len) = plan_total_len(&plan)
    {
        return Out::from_exact(total_len, |writer| {
            let Some((inner, outer)) = plan.axes().split_first() else {
                return;
            };
            if total_len == 0 {
                return;
            }
            let mut base = array.cursor();
            if plan.base_offset() != 0 {
                unsafe { base.advance(plan.base_offset()) };
            }
            let inner_len = inner.len();
            let inner_stride = inner.stride();

            walk_outer(base, outer, &mut |cursor| {
                let _ =
                    unsafe { writer.write_mapped_cursor(cursor, inner_len, inner_stride, &mut f) };
            });
        });
    }

    let len = array
        .layout()
        .shape()
        .size()
        .unwrap_or_else(|| array.layout().offsets().count());
    Out::from_exact(len, |writer| {
        fold_fallback(array, (), |(), item| {
            let _ = writer.push(f(item));
        });
    })
}

pub struct Map<'a, C: Cursor, L: Layout, F> {
    array: &'a ArrayRef<C, L>,
    f: F,
}

impl<C: Cursor, L: Layout, F> fmt::Debug for Map<'_, C, L, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Map").finish_non_exhaustive()
    }
}

impl<'a, C: Cursor, L: Layout, F> Map<'a, C, L, F> {
    pub(crate) const fn new(array: &'a ArrayRef<C, L>, f: F) -> Self {
        Self { array, f }
    }
}

impl<'a, C, L, U, F> Map<'a, C, L, F>
where
    C: Cursor,
    L: AffineTraversal,
    F: FnMut(C::Item<'a>) -> U,
{
    #[must_use]
    pub fn collect<Out: FromArray<U>>(self) -> Out {
        collect_mapped_array(self.array, self.f)
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use nd_storage::CursorStorage;

    fn validate_axes_bounds(
        storage_len: usize,
        zero_position: usize,
        base_offset: isize,
        axes: &[AffineAxis],
    ) -> Option<(usize, usize)> {
        if axes.is_empty() {
            return Some((0, 0));
        }

        let zero_isize = isize::try_from(zero_position).ok()?;
        let storage_len_isize = isize::try_from(storage_len).ok()?;
        let start_isize = zero_isize.checked_add(base_offset)?;
        let mut min_pos = start_isize;
        let mut max_pos = start_isize;
        let mut total_len = 1_usize;

        for axis in axes {
            let len = axis.len();
            if len == 0 {
                return Some((0, 0));
            }
            total_len = total_len.checked_mul(len)?;
            let steps = isize::try_from(len - 1).ok()?;
            let span = steps.checked_mul(axis.stride())?;
            if span >= 0 {
                max_pos = max_pos.checked_add(span)?;
            } else {
                min_pos = min_pos.checked_add(span)?;
            }
        }

        if min_pos < 0 || max_pos >= storage_len_isize {
            return None;
        }

        let start_pos = usize::try_from(start_isize).ok()?;
        Some((start_pos, total_len))
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn fold_plan_1d_is_sound() {
        let slice_len: usize = kani::any();
        kani::assume(slice_len <= 4);
        let data = [0_u8, 1, 2, 3];
        let slice = &data[..slice_len];

        let zero_position: usize = kani::any();
        kani::assume(zero_position <= 4);
        let base_offset: isize = kani::any();
        kani::assume((-4..=4).contains(&base_offset));
        let len: usize = kani::any();
        kani::assume(len <= 4);
        let stride: isize = kani::any();
        kani::assume((-2..=2).contains(&stride));

        let axes = [AffineAxis::new(len, stride)];
        if let Some((_start_pos, _total_len)) =
            validate_axes_bounds(slice.len(), zero_position, base_offset, &axes)
            && zero_position <= slice.len()
        {
            let cursor = unsafe { slice.cursor_at(zero_position) };
            let sum = fold_axes(cursor, base_offset, &axes, 0_usize, |acc, &x| {
                acc + usize::from(x)
            });
            let expected_count = if len == 0 { 0 } else { len };
            assert!(sum <= expected_count * 3);
        }
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn slice_writer_vec_collect_is_sound() {
        let len: usize = kani::any();
        kani::assume(len <= 6);
        let src = [10_u8, 20, 30, 40, 50, 60];
        let slice = &src[..len];

        let out: Vec<u16> = Vec::from_exact(len, |writer| {
            let ok = writer.write_mapped_slice(slice, |&x| u16::from(x) + 1);
            assert!(ok);
        });
        assert!(out.len() == len);
        let mut i = 0;
        while i < len {
            assert!(out[i] == u16::from(slice[i]) + 1);
            i += 1;
        }
    }
}
