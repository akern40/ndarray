use alloc::vec::Vec;
use core::fmt;
use core::mem::MaybeUninit;

use nd_layout::{AffineAxis, AffinePlan, AffineTraversal, Layout, Shape};
use nd_storage::{CursorStorage, RawCursor, Storage};

use crate::ArrayBase;

#[derive(Debug, Clone, Copy)]
pub(crate) struct ValidatedPlan<'a> {
    start_pos: usize,
    total_len: usize,
    axes: &'a [AffineAxis],
}

pub(crate) fn validate_axes_bounds(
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

pub(crate) fn validate_plan(
    storage_len: usize,
    zero_position: usize,
    plan: &AffinePlan,
) -> Option<ValidatedPlan<'_>> {
    let axes = plan.axes();
    let (start_pos, total_len) =
        validate_axes_bounds(storage_len, zero_position, plan.base_offset(), axes)?;
    Some(ValidatedPlan {
        start_pos,
        total_len,
        axes,
    })
}

fn walk_outer_iter<C, F>(
    base: C,
    outer: &[AffineAxis],
    stack: &mut [(C, usize)],
    visit_inner: &mut F,
) where
    C: RawCursor,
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
    C: RawCursor,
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

pub(crate) fn fold_validated<'a, S, B, F>(
    storage: &'a S,
    validated: ValidatedPlan<'_>,
    init: B,
    mut f: F,
) -> B
where
    S: CursorStorage,
    F: FnMut(B, <S::Cursor<'a> as RawCursor>::Item) -> B,
{
    if validated.total_len == 0 {
        return init;
    }
    let Some((inner, outer)) = validated.axes.split_first() else {
        return init;
    };

    let base = unsafe { storage.cursor_at(validated.start_pos) };
    let inner_len = inner.len();
    let inner_stride = inner.stride();
    let mut acc = Some(init);

    walk_outer(base, outer, &mut |cursor| {
        if let Some(current) = acc.take() {
            acc = Some(unsafe { cursor.fold_run(inner_len, inner_stride, current, &mut f) });
        }
    });

    let Some(result) = acc else { unreachable!() };
    result
}

pub(crate) fn for_each_validated<'a, S, F>(storage: &'a S, validated: ValidatedPlan<'_>, mut f: F)
where
    S: CursorStorage,
    F: FnMut(<S::Cursor<'a> as RawCursor>::Item),
{
    fold_validated(storage, validated, (), |(), elem| f(elem));
}

pub(crate) fn fold_fallback<'a, S, L, B, F>(array: &'a ArrayBase<S, L>, mut init: B, mut f: F) -> B
where
    S: CursorStorage,
    L: Layout,
    F: FnMut(B, <S::Cursor<'a> as RawCursor>::Item) -> B,
{
    let storage = array.storage();
    let zero_position = *array.zero_position();
    let storage_len = storage.cursor_len();

    for offset in array.layout().offsets() {
        if let Some(pos) = storage.displace(&zero_position, offset)
            && pos < storage_len
        {
            let cursor = unsafe { storage.cursor_at(pos) };
            let item = unsafe { cursor.read() };
            init = f(init, item);
        }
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

    unsafe fn write_mapped_cursor<C, F>(
        &mut self,
        cursor: C,
        len: usize,
        stride: isize,
        f: F,
    ) -> bool
    where
        C: RawCursor,
        F: FnMut(C::Item) -> T,
    {
        let Some(end) = self.written.checked_add(len) else {
            return false;
        };
        let Some(dst) = self.buf.get_mut(self.written..end) else {
            return false;
        };
        unsafe {
            cursor.write_mapped_run(len, stride, dst, f);
        }
        self.written = end;
        true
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

pub(crate) fn collect_mapped_array<'a, S, L, U, C, F>(array: &'a ArrayBase<S, L>, mut f: F) -> C
where
    S: CursorStorage,
    L: AffineTraversal,
    C: FromArray<U>,
    F: FnMut(<S::Cursor<'a> as RawCursor>::Item) -> U,
{
    let storage = array.storage();
    let zero_position = *array.zero_position();

    if let Some(plan) = array.layout().ordered_plan()
        && let Some(validated) = validate_plan(storage.cursor_len(), zero_position, &plan)
    {
        return C::from_exact(validated.total_len, |writer| {
            let Some((inner, outer)) = validated.axes.split_first() else {
                return;
            };
            let base = unsafe { storage.cursor_at(validated.start_pos) };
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
    C::from_exact(len, |writer| {
        fold_fallback(array, (), |(), item| {
            let _ = writer.push(f(item));
        });
    })
}

pub struct Map<'a, S: Storage, L: Layout, F> {
    array: &'a ArrayBase<S, L>,
    f: F,
}

impl<S: Storage, L: Layout, F> fmt::Debug for Map<'_, S, L, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Map").finish_non_exhaustive()
    }
}

impl<'a, S: Storage, L: Layout, F> Map<'a, S, L, F> {
    pub(crate) const fn new(array: &'a ArrayBase<S, L>, f: F) -> Self {
        Self { array, f }
    }
}

impl<'a, S, L, U, F> Map<'a, S, L, F>
where
    S: CursorStorage,
    L: AffineTraversal,
    F: FnMut(<S::Cursor<'a> as RawCursor>::Item) -> U,
{
    #[must_use]
    pub fn collect<C: FromArray<U>>(self) -> C {
        collect_mapped_array(self.array, self.f)
    }
}

#[cfg(kani)]
mod kani_proofs {
    use nd_storage::BitSlice;

    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn validated_plan_1d_is_sound() {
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
        if let Some((start_pos, total_len)) =
            validate_axes_bounds(slice.len(), zero_position, base_offset, &axes)
        {
            let validated = ValidatedPlan {
                start_pos,
                total_len,
                axes: &axes,
            };
            let sum = fold_validated(&slice, validated, 0_usize, |acc, &x| acc + usize::from(x));
            let expected_count = if len == 0 { 0 } else { len };
            assert!(sum <= expected_count * 3);
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn validated_plan_2d_is_sound() {
        let slice_len: usize = kani::any();
        kani::assume(slice_len <= 4);
        let data = [1_u8; 4];
        let slice = &data[..slice_len];

        let zero_position: usize = kani::any();
        kani::assume(zero_position <= 4);
        let base_offset: isize = kani::any();
        kani::assume((-2..=2).contains(&base_offset));
        let inner_len: usize = kani::any();
        kani::assume(inner_len <= 3);
        let inner_stride: isize = kani::any();
        kani::assume((-2..=2).contains(&inner_stride));
        let outer_len: usize = kani::any();
        kani::assume(outer_len <= 2);
        let outer_stride: isize = kani::any();
        kani::assume((-2..=2).contains(&outer_stride));

        let axes = [
            AffineAxis::new(inner_len, inner_stride),
            AffineAxis::new(outer_len, outer_stride),
        ];
        if let Some((start_pos, total_len)) =
            validate_axes_bounds(slice.len(), zero_position, base_offset, &axes)
        {
            let validated = ValidatedPlan {
                start_pos,
                total_len,
                axes: &axes,
            };
            let sum = fold_validated(&slice, validated, 0_usize, |acc, &x| acc + usize::from(x));
            assert!(sum == inner_len * outer_len);
        }
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn validated_plan_3d_is_sound() {
        let slice_len: usize = kani::any();
        kani::assume(slice_len <= 4);
        let data = [1_u8; 4];
        let slice = &data[..slice_len];

        let zero_position: usize = kani::any();
        kani::assume(zero_position <= 4);
        let base_offset: isize = kani::any();
        kani::assume((-2..=2).contains(&base_offset));
        let len0: usize = kani::any();
        kani::assume((1..=2).contains(&len0));
        let stride0: isize = kani::any();
        kani::assume((-2..=2).contains(&stride0));
        let len1: usize = kani::any();
        kani::assume((1..=2).contains(&len1));
        let stride1: isize = kani::any();
        kani::assume((-2..=2).contains(&stride1));
        let len2: usize = kani::any();
        kani::assume((1..=2).contains(&len2));
        let stride2: isize = kani::any();
        kani::assume((-2..=2).contains(&stride2));

        let axes = [
            AffineAxis::new(len0, stride0),
            AffineAxis::new(len1, stride1),
            AffineAxis::new(len2, stride2),
        ];
        if let Some((start_pos, total_len)) =
            validate_axes_bounds(slice.len(), zero_position, base_offset, &axes)
        {
            let validated = ValidatedPlan {
                start_pos,
                total_len,
                axes: &axes,
            };
            let sum = fold_validated(&slice, validated, 0_usize, |acc, &x| acc + usize::from(x));
            assert!(sum == len0 * len1 * len2);
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn validated_bit_plan_2d_is_sound() {
        let word: u64 = kani::any();
        let words = [word];
        let bit_offset: usize = kani::any();
        kani::assume(bit_offset <= 60);
        let bit_len: usize = kani::any();
        kani::assume(bit_len <= 4);
        let Some(bits) = BitSlice::from_offset(&words, bit_offset, bit_len) else {
            return;
        };

        let zero_position: usize = kani::any();
        kani::assume(zero_position <= 4);
        let base_offset: isize = kani::any();
        kani::assume((-2..=2).contains(&base_offset));
        let inner_len: usize = kani::any();
        kani::assume(inner_len <= 3);
        let inner_stride: isize = kani::any();
        kani::assume((-2..=2).contains(&inner_stride));
        let outer_len: usize = kani::any();
        kani::assume(outer_len <= 2);
        let outer_stride: isize = kani::any();
        kani::assume((-2..=2).contains(&outer_stride));

        let axes = [
            AffineAxis::new(inner_len, inner_stride),
            AffineAxis::new(outer_len, outer_stride),
        ];
        if let Some((start_pos, total_len)) =
            validate_axes_bounds(bits.len(), zero_position, base_offset, &axes)
        {
            let validated = ValidatedPlan {
                start_pos,
                total_len,
                axes: &axes,
            };
            let ones = fold_validated(&bits, validated, 0_usize, |acc, b| acc + usize::from(b));
            assert!(ones <= inner_len * outer_len);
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
