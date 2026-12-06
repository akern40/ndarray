use alloc::vec::Vec;
use core::fmt;
use core::mem::MaybeUninit;

use nd_layout::{AffineAxis, AffinePlan, AffineTraversal, Layout, Shape};
use nd_storage::{ContiguousMemory, Storage};

use crate::ArrayBase;

#[derive(Debug, Clone, Copy)]
pub(crate) struct ValidatedPlan<'a> {
    start_pos: usize,
    total_len: usize,
    axes: &'a [AffineAxis],
}

pub(crate) fn validate_axes_bounds(
    slice_len: usize,
    zero_position: usize,
    base_offset: isize,
    axes: &[AffineAxis],
) -> Option<(usize, usize)> {
    if axes.is_empty() {
        return Some((0, 0));
    }

    let zero_isize = isize::try_from(zero_position).ok()?;
    let slice_len_isize = isize::try_from(slice_len).ok()?;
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

    if min_pos < 0 || max_pos >= slice_len_isize {
        return None;
    }

    let start_pos = usize::try_from(start_isize).ok()?;
    Some((start_pos, total_len))
}

pub(crate) fn validate_plan(
    slice_len: usize,
    zero_position: usize,
    plan: &AffinePlan,
) -> Option<ValidatedPlan<'_>> {
    let axes = plan.axes();
    let (start_pos, total_len) =
        validate_axes_bounds(slice_len, zero_position, plan.base_offset(), axes)?;
    Some(ValidatedPlan {
        start_pos,
        total_len,
        axes,
    })
}

fn walk_outer_iter<T, F>(
    base: *const T,
    outer: &[AffineAxis],
    stack: &mut [(*const T, usize)],
    visit_inner: &mut F,
) where
    F: FnMut(*const T),
{
    let depth = outer.len();
    let Some(top) = stack.get_mut(depth - 1) else {
        return;
    };
    *top = (base, 0);
    let mut level = depth - 1;

    loop {
        let Some(&(ptr, idx)) = stack.get(level) else {
            return;
        };
        let Some(axis) = outer.get(level) else {
            return;
        };

        if idx < axis.len() {
            let next_ptr = if idx == 0 {
                ptr
            } else {
                unsafe { ptr.offset(axis.stride()) }
            };
            if let Some(entry) = stack.get_mut(level) {
                *entry = (next_ptr, idx + 1);
            }
            if level == 0 {
                visit_inner(next_ptr);
            } else {
                level -= 1;
                if let Some(child) = stack.get_mut(level) {
                    *child = (next_ptr, 0);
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

fn walk_outer<T, F>(base: *const T, outer: &[AffineAxis], visit_inner: &mut F)
where
    F: FnMut(*const T),
{
    match outer {
        [] => visit_inner(base),
        [axis] => {
            let len = axis.len();
            let stride = axis.stride();
            let mut ptr = base;
            let mut i = 0_usize;
            loop {
                visit_inner(ptr);
                i += 1;
                if i == len {
                    break;
                }
                ptr = unsafe { ptr.offset(stride) };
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

pub(crate) fn fold_validated<T, B, F>(
    slice: &[T],
    validated: ValidatedPlan<'_>,
    init: B,
    mut f: F,
) -> B
where
    F: FnMut(B, &T) -> B,
{
    if validated.total_len == 0 {
        return init;
    }
    let Some((inner, outer)) = validated.axes.split_first() else {
        return init;
    };

    let base = unsafe { slice.as_ptr().add(validated.start_pos) };
    let inner_len = inner.len();
    let inner_stride = inner.stride();
    let mut acc = Some(init);

    if inner_stride == 1 {
        walk_outer(base, outer, &mut |ptr| {
            let run = unsafe { core::slice::from_raw_parts(ptr, inner_len) };
            if let Some(current) = acc.take() {
                acc = Some(run.iter().fold(current, &mut f));
            }
        });
    } else {
        walk_outer(base, outer, &mut |mut ptr| {
            if let Some(mut current) = acc.take() {
                let mut i = 0_usize;
                loop {
                    let elem = unsafe { &*ptr };
                    current = f(current, elem);
                    i += 1;
                    if i == inner_len {
                        break;
                    }
                    ptr = unsafe { ptr.offset(inner_stride) };
                }
                acc = Some(current);
            }
        });
    }

    let Some(result) = acc else { unreachable!() };
    result
}

pub(crate) fn for_each_validated<T, F>(slice: &[T], validated: ValidatedPlan<'_>, mut f: F)
where
    F: FnMut(&T),
{
    fold_validated(slice, validated, (), |(), elem| f(elem));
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

    pub(crate) fn write_mapped_zip2_slices<U1, U2, F>(
        &mut self,
        src1: &[U1],
        src2: &[U2],
        mut f: F,
    ) -> bool
    where
        F: FnMut(&U1, &U2) -> T,
    {
        let len = src1.len().min(src2.len());
        let Some(end) = self.written.checked_add(len) else {
            return false;
        };
        let Some(dst) = self.buf.get_mut(self.written..end) else {
            return false;
        };
        for ((slot, a), b) in dst.iter_mut().zip(src1).zip(src2) {
            slot.write(f(a, b));
        }
        self.written = end;
        true
    }

    pub(crate) fn write_mapped_zip3_slices<U1, U2, U3, F>(
        &mut self,
        src1: &[U1],
        src2: &[U2],
        src3: &[U3],
        mut f: F,
    ) -> bool
    where
        F: FnMut(&U1, &U2, &U3) -> T,
    {
        let len = src1.len().min(src2.len()).min(src3.len());
        let Some(end) = self.written.checked_add(len) else {
            return false;
        };
        let Some(dst) = self.buf.get_mut(self.written..end) else {
            return false;
        };
        for (((slot, a), b), c) in dst.iter_mut().zip(src1).zip(src2).zip(src3) {
            slot.write(f(a, b, c));
        }
        self.written = end;
        true
    }

    fn write_mapped_strided_ptr<U, F>(
        &mut self,
        mut ptr: *const U,
        len: usize,
        stride: isize,
        mut f: F,
    ) -> bool
    where
        F: FnMut(&U) -> T,
    {
        let Some(end) = self.written.checked_add(len) else {
            return false;
        };
        let Some(dst) = self.buf.get_mut(self.written..end) else {
            return false;
        };
        if let Some((last, head)) = dst.split_last_mut() {
            for slot in head {
                let elem = unsafe { &*ptr };
                slot.write(f(elem));
                ptr = unsafe { ptr.offset(stride) };
            }
            let elem = unsafe { &*ptr };
            last.write(f(elem));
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

pub(crate) fn collect_mapped_array<S, L, U, C, F>(array: &ArrayBase<S, L>, mut f: F) -> C
where
    S: ContiguousMemory,
    L: AffineTraversal,
    C: FromArray<U>,
    F: FnMut(&S::Elem) -> U,
{
    let slice = array.storage().as_slice();
    let zero_position = *array.zero_position();

    if let Some(plan) = array.layout().ordered_plan()
        && let Some(validated) = validate_plan(slice.len(), zero_position, &plan)
    {
        return C::from_exact(validated.total_len, |writer| {
            let Some((inner, outer)) = validated.axes.split_first() else {
                return;
            };
            let base = unsafe { slice.as_ptr().add(validated.start_pos) };
            let inner_len = inner.len();
            let inner_stride = inner.stride();

            if inner_stride == 1 {
                walk_outer(base, outer, &mut |ptr| {
                    let run = unsafe { core::slice::from_raw_parts(ptr, inner_len) };
                    let _ = writer.write_mapped_slice(run, &mut f);
                });
            } else {
                walk_outer(base, outer, &mut |ptr| {
                    let _ = writer.write_mapped_strided_ptr(ptr, inner_len, inner_stride, &mut f);
                });
            }
        });
    }

    let len = array
        .layout()
        .shape()
        .size()
        .unwrap_or_else(|| array.iter().count());
    C::from_exact(len, |writer| {
        for elem in array {
            let _ = writer.push(f(elem));
        }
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

impl<S, L, U, F> Map<'_, S, L, F>
where
    S: ContiguousMemory,
    L: AffineTraversal,
    F: FnMut(&S::Elem) -> U,
{
    #[must_use]
    pub fn collect<C: FromArray<U>>(self) -> C {
        collect_mapped_array(self.array, self.f)
    }
}

#[cfg(kani)]
mod kani_proofs {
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
            let sum = fold_validated(slice, validated, 0_usize, |acc, &x| acc + usize::from(x));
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
            let sum = fold_validated(slice, validated, 0_usize, |acc, &x| acc + usize::from(x));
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
            let sum = fold_validated(slice, validated, 0_usize, |acc, &x| acc + usize::from(x));
            assert!(sum == len0 * len1 * len2);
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
