use alloc::vec::Vec;
use core::fmt;

use nd_layout::{AffineAxis, AffineTraversal, IndexSpace, Layout, Shape};
use nd_storage::{ContiguousMemory, Storage};

use crate::traversal::SliceWriter;
use crate::{ArrayBase, FromArray};

const INLINE_CAP: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ZipAxis<const K: usize> {
    len: usize,
    strides: [isize; K],
}

#[derive(Clone, Debug)]
enum ZipAxes<const K: usize> {
    Inline {
        buf: [ZipAxis<K>; INLINE_CAP],
        len: usize,
    },
    Heap(Vec<ZipAxis<K>>),
}

impl<const K: usize> ZipAxes<K> {
    fn new(capacity: usize) -> Self {
        if capacity > INLINE_CAP {
            return Self::Heap(Vec::with_capacity(capacity));
        }
        Self::Inline {
            buf: [ZipAxis {
                len: 0,
                strides: [0; K],
            }; INLINE_CAP],
            len: 0,
        }
    }

    fn push(&mut self, axis: ZipAxis<K>) {
        match self {
            Self::Inline { buf, len } => {
                if let Some(slot) = buf.get_mut(*len) {
                    *slot = axis;
                    *len += 1;
                } else {
                    let mut heap = Vec::with_capacity(INLINE_CAP + 1);
                    if let Some(prefix) = buf.get(..*len) {
                        heap.extend_from_slice(prefix);
                    }
                    heap.push(axis);
                    *self = Self::Heap(heap);
                }
            }
            Self::Heap(vec) => vec.push(axis),
        }
    }

    fn as_slice(&self) -> &[ZipAxis<K>] {
        match self {
            Self::Inline { buf, len } => buf.get(..*len).unwrap_or(&[]),
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [ZipAxis<K>] {
        match self {
            Self::Inline { buf, len } => buf.get_mut(..*len).unwrap_or(&mut []),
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
            Self::Heap(vec) => vec.truncate(new_len),
        }
    }
}

#[derive(Clone, Debug)]
struct ZipPlan<const K: usize> {
    base_offsets: [isize; K],
    axes: ZipAxes<K>,
}

#[derive(Clone, Copy, Debug)]
struct ValidatedZip<'a, const K: usize> {
    start_pos: [usize; K],
    total_len: usize,
    axes: &'a [ZipAxis<K>],
}

fn align_two_plans(
    base_a: isize,
    axes_a: &[AffineAxis],
    base_b: isize,
    axes_b: &[AffineAxis],
) -> Option<ZipPlan<2>> {
    if axes_a.is_empty() && axes_b.is_empty() {
        return Some(ZipPlan {
            base_offsets: [base_a, base_b],
            axes: ZipAxes::new(0),
        });
    }
    if axes_a.is_empty() || axes_b.is_empty() {
        return None;
    }

    let mut out = ZipAxes::new(axes_a.len().max(axes_b.len()));
    let mut ia = 0_usize;
    let mut ib = 0_usize;
    let mut cur_a = *axes_a.first()?;
    let mut cur_b = *axes_b.first()?;

    loop {
        let len_a = cur_a.len();
        let len_b = cur_b.len();
        if len_a == 0 || len_b == 0 {
            return Some(ZipPlan {
                base_offsets: [base_a, base_b],
                axes: ZipAxes::new(0),
            });
        }

        match len_a.cmp(&len_b) {
            core::cmp::Ordering::Equal => {
                out.push(ZipAxis {
                    len: len_a,
                    strides: [cur_a.stride(), cur_b.stride()],
                });
                ia += 1;
                ib += 1;
                match (axes_a.get(ia), axes_b.get(ib)) {
                    (Some(&na), Some(&nb)) => {
                        cur_a = na;
                        cur_b = nb;
                    }
                    (None, None) => break,
                    _ => return None,
                }
            }
            core::cmp::Ordering::Less => {
                if !len_b.is_multiple_of(len_a) {
                    return None;
                }
                let rem_b = len_b / len_a;
                let step_a = isize::try_from(len_a).ok()?;
                let next_stride_b = step_a.checked_mul(cur_b.stride())?;
                out.push(ZipAxis {
                    len: len_a,
                    strides: [cur_a.stride(), cur_b.stride()],
                });
                ia += 1;
                cur_a = *axes_a.get(ia)?;
                cur_b = AffineAxis::new(rem_b, next_stride_b);
            }
            core::cmp::Ordering::Greater => {
                if !len_a.is_multiple_of(len_b) {
                    return None;
                }
                let rem_a = len_a / len_b;
                let step_b = isize::try_from(len_b).ok()?;
                let next_stride_a = step_b.checked_mul(cur_a.stride())?;
                out.push(ZipAxis {
                    len: len_b,
                    strides: [cur_a.stride(), cur_b.stride()],
                });
                ib += 1;
                cur_b = *axes_b.get(ib)?;
                cur_a = AffineAxis::new(rem_a, next_stride_a);
            }
        }
    }

    Some(ZipPlan {
        base_offsets: [base_a, base_b],
        axes: out,
    })
}

fn align_three_plans(
    base_a: isize,
    axes_a: &[AffineAxis],
    base_b: isize,
    axes_b: &[AffineAxis],
    base_c: isize,
    axes_c: &[AffineAxis],
) -> Option<ZipPlan<3>> {
    let plan_ab = align_two_plans(base_a, axes_a, base_b, axes_b)?;
    let ab_axes = plan_ab.axes.as_slice();
    if ab_axes.is_empty() && axes_c.is_empty() {
        return Some(ZipPlan {
            base_offsets: [base_a, base_b, base_c],
            axes: ZipAxes::new(0),
        });
    }
    if ab_axes.is_empty() || axes_c.is_empty() {
        return None;
    }

    let mut out = ZipAxes::new(ab_axes.len().max(axes_c.len()));
    let mut iab = 0_usize;
    let mut ic = 0_usize;
    let mut cur_ab = *ab_axes.first()?;
    let mut cur_c = *axes_c.first()?;

    loop {
        let len_ab = cur_ab.len;
        let len_c = cur_c.len();
        if len_ab == 0 || len_c == 0 {
            return Some(ZipPlan {
                base_offsets: [base_a, base_b, base_c],
                axes: ZipAxes::new(0),
            });
        }

        match len_ab.cmp(&len_c) {
            core::cmp::Ordering::Equal => {
                out.push(ZipAxis {
                    len: len_ab,
                    strides: [cur_ab.strides[0], cur_ab.strides[1], cur_c.stride()],
                });
                iab += 1;
                ic += 1;
                match (ab_axes.get(iab), axes_c.get(ic)) {
                    (Some(&nab), Some(&nc)) => {
                        cur_ab = nab;
                        cur_c = nc;
                    }
                    (None, None) => break,
                    _ => return None,
                }
            }
            core::cmp::Ordering::Less => {
                if !len_c.is_multiple_of(len_ab) {
                    return None;
                }
                let rem_c = len_c / len_ab;
                let step_ab = isize::try_from(len_ab).ok()?;
                let next_stride_c = step_ab.checked_mul(cur_c.stride())?;
                out.push(ZipAxis {
                    len: len_ab,
                    strides: [cur_ab.strides[0], cur_ab.strides[1], cur_c.stride()],
                });
                iab += 1;
                cur_ab = *ab_axes.get(iab)?;
                cur_c = AffineAxis::new(rem_c, next_stride_c);
            }
            core::cmp::Ordering::Greater => {
                if !len_ab.is_multiple_of(len_c) {
                    return None;
                }
                let rem_ab = len_ab / len_c;
                let step_c = isize::try_from(len_c).ok()?;
                let next_stride_a = step_c.checked_mul(cur_ab.strides[0])?;
                let next_stride_b = step_c.checked_mul(cur_ab.strides[1])?;
                out.push(ZipAxis {
                    len: len_c,
                    strides: [cur_ab.strides[0], cur_ab.strides[1], cur_c.stride()],
                });
                ic += 1;
                cur_c = *axes_c.get(ic)?;
                cur_ab = ZipAxis {
                    len: rem_ab,
                    strides: [next_stride_a, next_stride_b],
                };
            }
        }
    }

    Some(ZipPlan {
        base_offsets: [base_a, base_b, base_c],
        axes: out,
    })
}

fn axis_locality_key<const K: usize>(axis: &ZipAxis<K>) -> (bool, usize, usize) {
    let mut min_nonzero = usize::MAX;
    let mut sum = 0_usize;
    for stride in axis.strides {
        let abs = stride.unsigned_abs();
        sum = sum.saturating_add(abs);
        if abs > 0 && abs < min_nonzero {
            min_nonzero = abs;
        }
    }
    (min_nonzero == usize::MAX, min_nonzero, sum)
}

fn coalesce_zip_axes<const K: usize>(axes: &mut ZipAxes<K>) {
    let slice = axes.as_mut_slice();
    if slice.len() <= 1 {
        return;
    }

    let mut write = 0_usize;
    for read in 1..slice.len() {
        let Some(&prev) = slice.get(write) else {
            break;
        };
        let Some(&next) = slice.get(read) else {
            break;
        };
        let can_coalesce = isize::try_from(prev.len).is_ok_and(|n| {
            prev.strides
                .iter()
                .zip(next.strides.iter())
                .all(|(&ps, &ns)| n.checked_mul(ps) == Some(ns))
        });
        if can_coalesce && let Some(combined_len) = prev.len.checked_mul(next.len) {
            if let Some(slot) = slice.get_mut(write) {
                *slot = ZipAxis {
                    len: combined_len,
                    strides: prev.strides,
                };
            }
        } else {
            write += 1;
            if let Some(slot) = slice.get_mut(write) {
                *slot = next;
            }
        }
    }
    axes.truncate(write + 1);
}

fn optimize_unordered<const K: usize>(plan: &mut ZipPlan<K>) -> Option<()> {
    for axis in plan.axes.as_mut_slice() {
        let first_nonzero = axis.strides.iter().copied().find(|&s| s != 0).unwrap_or(0);
        if first_nonzero < 0 {
            let steps = isize::try_from(axis.len.checked_sub(1)?).ok()?;
            let mut next_bases = plan.base_offsets;
            let mut next_strides = axis.strides;
            for ((base, stride), &orig_stride) in next_bases
                .iter_mut()
                .zip(next_strides.iter_mut())
                .zip(axis.strides.iter())
            {
                let shift = steps.checked_mul(orig_stride)?;
                *base = base.checked_add(shift)?;
                *stride = orig_stride.checked_neg()?;
            }
            plan.base_offsets = next_bases;
            axis.strides = next_strides;
        }
    }

    plan.axes
        .as_mut_slice()
        .sort_unstable_by_key(axis_locality_key);
    coalesce_zip_axes(&mut plan.axes);
    Some(())
}

fn validate_zip_axis_bounds<const K: usize>(
    slice_len: usize,
    zero_position: usize,
    base_offset: isize,
    axes: &[ZipAxis<K>],
    input: usize,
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
        let len = axis.len;
        if len == 0 {
            return Some((0, 0));
        }
        total_len = total_len.checked_mul(len)?;
        let steps = isize::try_from(len - 1).ok()?;
        let stride = *axis.strides.get(input)?;
        let span = steps.checked_mul(stride)?;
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

fn validate_zip_plan<const K: usize>(
    slice_lens: [usize; K],
    zero_positions: [usize; K],
    plan: &ZipPlan<K>,
) -> Option<ValidatedZip<'_, K>> {
    let axes = plan.axes.as_slice();
    let mut start_pos = [0_usize; K];
    let mut total_len = 0_usize;

    for k in 0..K {
        let slice_len = *slice_lens.get(k)?;
        let zero_pos = *zero_positions.get(k)?;
        let base_off = *plan.base_offsets.get(k)?;
        let (sp, tl) = validate_zip_axis_bounds(slice_len, zero_pos, base_off, axes, k)?;
        if let Some(slot) = start_pos.get_mut(k) {
            *slot = sp;
        }
        total_len = tl;
    }

    Some(ValidatedZip {
        start_pos,
        total_len,
        axes,
    })
}

fn walk_outer_2_iter<T1, T2, F>(
    base1: *const T1,
    base2: *const T2,
    outer: &[ZipAxis<2>],
    stack: &mut [(*const T1, *const T2, usize)],
    visit_inner: &mut F,
) where
    F: FnMut(*const T1, *const T2),
{
    let depth = outer.len();
    let Some(top) = stack.get_mut(depth - 1) else {
        return;
    };
    *top = (base1, base2, 0);
    let mut level = depth - 1;

    loop {
        let Some(&(p1, p2, idx)) = stack.get(level) else {
            return;
        };
        let Some(axis) = outer.get(level) else {
            return;
        };

        if idx < axis.len {
            let (next_p1, next_p2) = if idx == 0 {
                (p1, p2)
            } else {
                let np1 = unsafe { p1.offset(axis.strides[0]) };
                let np2 = unsafe { p2.offset(axis.strides[1]) };
                (np1, np2)
            };
            if let Some(entry) = stack.get_mut(level) {
                *entry = (next_p1, next_p2, idx + 1);
            }
            if level == 0 {
                visit_inner(next_p1, next_p2);
            } else {
                level -= 1;
                if let Some(child) = stack.get_mut(level) {
                    *child = (next_p1, next_p2, 0);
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

fn walk_outer_2<T1, T2, F>(
    base1: *const T1,
    base2: *const T2,
    outer: &[ZipAxis<2>],
    visit_inner: &mut F,
) where
    F: FnMut(*const T1, *const T2),
{
    match outer {
        [] => visit_inner(base1, base2),
        [axis] => {
            let len = axis.len;
            let s1 = axis.strides[0];
            let s2 = axis.strides[1];
            let mut p1 = base1;
            let mut p2 = base2;
            let mut i = 0_usize;
            loop {
                visit_inner(p1, p2);
                i += 1;
                if i == len {
                    break;
                }
                p1 = unsafe { p1.offset(s1) };
                p2 = unsafe { p2.offset(s2) };
            }
        }
        _ => {
            if outer.len() <= INLINE_CAP {
                let mut stack = [(base1, base2, 0_usize); INLINE_CAP];
                walk_outer_2_iter(base1, base2, outer, &mut stack, visit_inner);
            } else {
                let mut stack = alloc::vec![(base1, base2, 0_usize); outer.len()];
                walk_outer_2_iter(base1, base2, outer, &mut stack, visit_inner);
            }
        }
    }
}

fn fold_validated_2<T1, T2, B, F>(
    slice1: &[T1],
    slice2: &[T2],
    validated: ValidatedZip<'_, 2>,
    init: B,
    mut f: F,
) -> B
where
    F: FnMut(B, &T1, &T2) -> B,
{
    if validated.total_len == 0 {
        return init;
    }
    let Some((inner, outer)) = validated.axes.split_first() else {
        return init;
    };

    let base1 = unsafe { slice1.as_ptr().add(validated.start_pos[0]) };
    let base2 = unsafe { slice2.as_ptr().add(validated.start_pos[1]) };
    let inner_len = inner.len;
    let s1 = inner.strides[0];
    let s2 = inner.strides[1];
    let mut acc = Some(init);

    if s1 == 1 && s2 == 1 {
        walk_outer_2(base1, base2, outer, &mut |p1, p2| {
            let run1 = unsafe { core::slice::from_raw_parts(p1, inner_len) };
            let run2 = unsafe { core::slice::from_raw_parts(p2, inner_len) };
            if let Some(current) = acc.take() {
                acc = Some(run1.iter().zip(run2).fold(current, |a, (x, y)| f(a, x, y)));
            }
        });
    } else {
        walk_outer_2(base1, base2, outer, &mut |mut p1, mut p2| {
            if let Some(mut current) = acc.take() {
                let mut i = 0_usize;
                loop {
                    let e1 = unsafe { &*p1 };
                    let e2 = unsafe { &*p2 };
                    current = f(current, e1, e2);
                    i += 1;
                    if i == inner_len {
                        break;
                    }
                    p1 = unsafe { p1.offset(s1) };
                    p2 = unsafe { p2.offset(s2) };
                }
                acc = Some(current);
            }
        });
    }

    let Some(result) = acc else { unreachable!() };
    result
}

fn write_zip2_strided<T1, T2, U, F>(
    writer: &mut SliceWriter<'_, U>,
    mut p1: *const T1,
    mut p2: *const T2,
    len: usize,
    s1: isize,
    s2: isize,
    f: &mut F,
) where
    F: FnMut(&T1, &T2) -> U,
{
    let mut i = 0_usize;
    if len == 0 {
        return;
    }
    loop {
        let e1 = unsafe { &*p1 };
        let e2 = unsafe { &*p2 };
        let _ = writer.push(f(e1, e2));
        i += 1;
        if i == len {
            break;
        }
        p1 = unsafe { p1.offset(s1) };
        p2 = unsafe { p2.offset(s2) };
    }
}

fn collect_validated_2<T1, T2, U, C, F>(
    slice1: &[T1],
    slice2: &[T2],
    validated: ValidatedZip<'_, 2>,
    mut f: F,
) -> C
where
    C: FromArray<U>,
    F: FnMut(&T1, &T2) -> U,
{
    C::from_exact(validated.total_len, |writer| {
        if validated.total_len == 0 {
            return;
        }
        let Some((inner, outer)) = validated.axes.split_first() else {
            return;
        };
        let base1 = unsafe { slice1.as_ptr().add(validated.start_pos[0]) };
        let base2 = unsafe { slice2.as_ptr().add(validated.start_pos[1]) };
        let inner_len = inner.len;
        let s1 = inner.strides[0];
        let s2 = inner.strides[1];

        if s1 == 1 && s2 == 1 {
            walk_outer_2(base1, base2, outer, &mut |p1, p2| {
                let run1 = unsafe { core::slice::from_raw_parts(p1, inner_len) };
                let run2 = unsafe { core::slice::from_raw_parts(p2, inner_len) };
                let _ = writer.write_mapped_zip2_slices(run1, run2, &mut f);
            });
        } else {
            walk_outer_2(base1, base2, outer, &mut |p1, p2| {
                write_zip2_strided(writer, p1, p2, inner_len, s1, s2, &mut f);
            });
        }
    })
}

fn walk_outer_3_iter<T1, T2, T3, F>(
    base1: *const T1,
    base2: *const T2,
    base3: *const T3,
    outer: &[ZipAxis<3>],
    stack: &mut [(*const T1, *const T2, *const T3, usize)],
    visit_inner: &mut F,
) where
    F: FnMut(*const T1, *const T2, *const T3),
{
    let depth = outer.len();
    let Some(top) = stack.get_mut(depth - 1) else {
        return;
    };
    *top = (base1, base2, base3, 0);
    let mut level = depth - 1;

    loop {
        let Some(&(p1, p2, p3, idx)) = stack.get(level) else {
            return;
        };
        let Some(axis) = outer.get(level) else {
            return;
        };

        if idx < axis.len {
            let (next_p1, next_p2, next_p3) = if idx == 0 {
                (p1, p2, p3)
            } else {
                let np1 = unsafe { p1.offset(axis.strides[0]) };
                let np2 = unsafe { p2.offset(axis.strides[1]) };
                let np3 = unsafe { p3.offset(axis.strides[2]) };
                (np1, np2, np3)
            };
            if let Some(entry) = stack.get_mut(level) {
                *entry = (next_p1, next_p2, next_p3, idx + 1);
            }
            if level == 0 {
                visit_inner(next_p1, next_p2, next_p3);
            } else {
                level -= 1;
                if let Some(child) = stack.get_mut(level) {
                    *child = (next_p1, next_p2, next_p3, 0);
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

fn walk_outer_3<T1, T2, T3, F>(
    base1: *const T1,
    base2: *const T2,
    base3: *const T3,
    outer: &[ZipAxis<3>],
    visit_inner: &mut F,
) where
    F: FnMut(*const T1, *const T2, *const T3),
{
    match outer {
        [] => visit_inner(base1, base2, base3),
        [axis] => {
            let len = axis.len;
            let s1 = axis.strides[0];
            let s2 = axis.strides[1];
            let s3 = axis.strides[2];
            let mut p1 = base1;
            let mut p2 = base2;
            let mut p3 = base3;
            let mut i = 0_usize;
            loop {
                visit_inner(p1, p2, p3);
                i += 1;
                if i == len {
                    break;
                }
                p1 = unsafe { p1.offset(s1) };
                p2 = unsafe { p2.offset(s2) };
                p3 = unsafe { p3.offset(s3) };
            }
        }
        _ => {
            if outer.len() <= INLINE_CAP {
                let mut stack = [(base1, base2, base3, 0_usize); INLINE_CAP];
                walk_outer_3_iter(base1, base2, base3, outer, &mut stack, visit_inner);
            } else {
                let mut stack = alloc::vec![(base1, base2, base3, 0_usize); outer.len()];
                walk_outer_3_iter(base1, base2, base3, outer, &mut stack, visit_inner);
            }
        }
    }
}

fn fold_validated_3<T1, T2, T3, B, F>(
    slice1: &[T1],
    slice2: &[T2],
    slice3: &[T3],
    validated: ValidatedZip<'_, 3>,
    init: B,
    mut f: F,
) -> B
where
    F: FnMut(B, &T1, &T2, &T3) -> B,
{
    if validated.total_len == 0 {
        return init;
    }
    let Some((inner, outer)) = validated.axes.split_first() else {
        return init;
    };

    let base1 = unsafe { slice1.as_ptr().add(validated.start_pos[0]) };
    let base2 = unsafe { slice2.as_ptr().add(validated.start_pos[1]) };
    let base3 = unsafe { slice3.as_ptr().add(validated.start_pos[2]) };
    let inner_len = inner.len;
    let s1 = inner.strides[0];
    let s2 = inner.strides[1];
    let s3 = inner.strides[2];
    let mut acc = Some(init);

    if s1 == 1 && s2 == 1 && s3 == 1 {
        walk_outer_3(base1, base2, base3, outer, &mut |p1, p2, p3| {
            let run1 = unsafe { core::slice::from_raw_parts(p1, inner_len) };
            let run2 = unsafe { core::slice::from_raw_parts(p2, inner_len) };
            let run3 = unsafe { core::slice::from_raw_parts(p3, inner_len) };
            if let Some(current) = acc.take() {
                acc = Some(
                    run1.iter()
                        .zip(run2)
                        .zip(run3)
                        .fold(current, |a, ((x, y), z)| f(a, x, y, z)),
                );
            }
        });
    } else {
        walk_outer_3(base1, base2, base3, outer, &mut |mut p1, mut p2, mut p3| {
            if let Some(mut current) = acc.take() {
                let mut i = 0_usize;
                loop {
                    let e1 = unsafe { &*p1 };
                    let e2 = unsafe { &*p2 };
                    let e3 = unsafe { &*p3 };
                    current = f(current, e1, e2, e3);
                    i += 1;
                    if i == inner_len {
                        break;
                    }
                    p1 = unsafe { p1.offset(s1) };
                    p2 = unsafe { p2.offset(s2) };
                    p3 = unsafe { p3.offset(s3) };
                }
                acc = Some(current);
            }
        });
    }

    let Some(result) = acc else { unreachable!() };
    result
}

fn write_zip3_strided<T1, T2, T3, U, F>(
    writer: &mut SliceWriter<'_, U>,
    mut p1: *const T1,
    mut p2: *const T2,
    mut p3: *const T3,
    len: usize,
    strides: [isize; 3],
    f: &mut F,
) where
    F: FnMut(&T1, &T2, &T3) -> U,
{
    let mut i = 0_usize;
    if len == 0 {
        return;
    }
    loop {
        let e1 = unsafe { &*p1 };
        let e2 = unsafe { &*p2 };
        let e3 = unsafe { &*p3 };
        let _ = writer.push(f(e1, e2, e3));
        i += 1;
        if i == len {
            break;
        }
        p1 = unsafe { p1.offset(strides[0]) };
        p2 = unsafe { p2.offset(strides[1]) };
        p3 = unsafe { p3.offset(strides[2]) };
    }
}

fn collect_validated_3<T1, T2, T3, U, C, F>(
    slice1: &[T1],
    slice2: &[T2],
    slice3: &[T3],
    validated: ValidatedZip<'_, 3>,
    mut f: F,
) -> C
where
    C: FromArray<U>,
    F: FnMut(&T1, &T2, &T3) -> U,
{
    C::from_exact(validated.total_len, |writer| {
        if validated.total_len == 0 {
            return;
        }
        let Some((inner, outer)) = validated.axes.split_first() else {
            return;
        };
        let base1 = unsafe { slice1.as_ptr().add(validated.start_pos[0]) };
        let base2 = unsafe { slice2.as_ptr().add(validated.start_pos[1]) };
        let base3 = unsafe { slice3.as_ptr().add(validated.start_pos[2]) };
        let inner_len = inner.len;
        let strides = inner.strides;

        if strides == [1, 1, 1] {
            walk_outer_3(base1, base2, base3, outer, &mut |p1, p2, p3| {
                let run1 = unsafe { core::slice::from_raw_parts(p1, inner_len) };
                let run2 = unsafe { core::slice::from_raw_parts(p2, inner_len) };
                let run3 = unsafe { core::slice::from_raw_parts(p3, inner_len) };
                let _ = writer.write_mapped_zip3_slices(run1, run2, run3, &mut f);
            });
        } else {
            walk_outer_3(base1, base2, base3, outer, &mut |p1, p2, p3| {
                write_zip3_strided(writer, p1, p2, p3, inner_len, strides, &mut f);
            });
        }
    })
}

fn shapes_match<L1: Layout, L2: Layout>(l1: &L1, l2: &L2) -> bool {
    l1.shape().iter_lens().eq(l2.shape().iter_lens())
}

pub struct Zip2<'a, 'b, S1: Storage, L1: Layout, S2: Storage, L2: Layout> {
    a: &'a ArrayBase<S1, L1>,
    b: &'b ArrayBase<S2, L2>,
}

impl<S1: Storage, L1: Layout, S2: Storage, L2: Layout> fmt::Debug for Zip2<'_, '_, S1, L1, S2, L2> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Zip2").finish_non_exhaustive()
    }
}

impl<'a, 'b, S1: Storage, L1: Layout, S2: Storage, L2: Layout> Zip2<'a, 'b, S1, L1, S2, L2> {
    #[must_use]
    pub fn try_new(a: &'a ArrayBase<S1, L1>, b: &'b ArrayBase<S2, L2>) -> Option<Self> {
        shapes_match(a.layout(), b.layout()).then_some(Self { a, b })
    }

    #[must_use]
    pub fn try_and<'c, S3: Storage, L3: Layout>(
        self,
        c: &'c ArrayBase<S3, L3>,
    ) -> Option<Zip3<'a, 'b, 'c, S1, L1, S2, L2, S3, L3>> {
        shapes_match(self.a.layout(), c.layout()).then_some(Zip3 {
            a: self.a,
            b: self.b,
            c,
        })
    }
}

impl<'a, 'b, S1, L1, S2, L2> Zip2<'a, 'b, S1, L1, S2, L2>
where
    S1: ContiguousMemory,
    L1: AffineTraversal,
    S2: ContiguousMemory,
    L2: AffineTraversal,
{
    pub fn for_each<F>(&self, mut f: F)
    where
        F: FnMut(&S1::Elem, &S2::Elem),
    {
        self.reduce_inner((), |(), x, y| f(x, y));
    }

    #[must_use]
    pub fn reduce<B, F>(&self, init: B, f: F) -> B
    where
        F: FnMut(B, &S1::Elem, &S2::Elem) -> B,
    {
        self.reduce_inner(init, f)
    }

    fn reduce_inner<B, F>(&self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &S1::Elem, &S2::Elem) -> B,
    {
        let s1 = self.a.storage().as_slice();
        let s2 = self.b.storage().as_slice();
        if let Some(p1) = self.a.layout().ordered_plan()
            && let Some(p2) = self.b.layout().ordered_plan()
            && let Some(mut zip_plan) =
                align_two_plans(p1.base_offset(), p1.axes(), p2.base_offset(), p2.axes())
            && optimize_unordered(&mut zip_plan).is_some()
            && let Some(validated) = validate_zip_plan(
                [s1.len(), s2.len()],
                [*self.a.zero_position(), *self.b.zero_position()],
                &zip_plan,
            )
        {
            return fold_validated_2(s1, s2, validated, init, f);
        }

        self.a
            .iter()
            .zip(self.b.iter())
            .fold(init, |acc, (x, y)| f(acc, x, y))
    }

    #[must_use]
    pub fn fold<B, F>(&self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &S1::Elem, &S2::Elem) -> B,
    {
        let s1 = self.a.storage().as_slice();
        let s2 = self.b.storage().as_slice();
        if let Some(p1) = self.a.layout().ordered_plan()
            && let Some(p2) = self.b.layout().ordered_plan()
            && let Some(mut zip_plan) =
                align_two_plans(p1.base_offset(), p1.axes(), p2.base_offset(), p2.axes())
        {
            coalesce_zip_axes(&mut zip_plan.axes);
            if let Some(validated) = validate_zip_plan(
                [s1.len(), s2.len()],
                [*self.a.zero_position(), *self.b.zero_position()],
                &zip_plan,
            ) {
                return fold_validated_2(s1, s2, validated, init, f);
            }
        }

        self.a
            .iter()
            .zip(self.b.iter())
            .fold(init, |acc, (x, y)| f(acc, x, y))
    }

    #[must_use]
    pub const fn map<U, F>(self, f: F) -> Zip2Map<'a, 'b, S1, L1, S2, L2, F>
    where
        F: FnMut(&S1::Elem, &S2::Elem) -> U,
    {
        Zip2Map { zip: self, f }
    }
}

pub struct Zip2Map<'a, 'b, S1: Storage, L1: Layout, S2: Storage, L2: Layout, F> {
    zip: Zip2<'a, 'b, S1, L1, S2, L2>,
    f: F,
}

impl<S1: Storage, L1: Layout, S2: Storage, L2: Layout, F> fmt::Debug
    for Zip2Map<'_, '_, S1, L1, S2, L2, F>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Zip2Map").finish_non_exhaustive()
    }
}

impl<S1, L1, S2, L2, U, F> Zip2Map<'_, '_, S1, L1, S2, L2, F>
where
    S1: ContiguousMemory,
    L1: AffineTraversal,
    S2: ContiguousMemory,
    L2: AffineTraversal,
    F: FnMut(&S1::Elem, &S2::Elem) -> U,
{
    #[must_use]
    pub fn collect<C: FromArray<U>>(mut self) -> C {
        let s1 = self.zip.a.storage().as_slice();
        let s2 = self.zip.b.storage().as_slice();
        if let Some(p1) = self.zip.a.layout().ordered_plan()
            && let Some(p2) = self.zip.b.layout().ordered_plan()
            && let Some(mut zip_plan) =
                align_two_plans(p1.base_offset(), p1.axes(), p2.base_offset(), p2.axes())
        {
            coalesce_zip_axes(&mut zip_plan.axes);
            if let Some(validated) = validate_zip_plan(
                [s1.len(), s2.len()],
                [*self.zip.a.zero_position(), *self.zip.b.zero_position()],
                &zip_plan,
            ) {
                return collect_validated_2(s1, s2, validated, self.f);
            }
        }

        let len = self
            .zip
            .a
            .shape()
            .size()
            .unwrap_or_else(|| self.zip.a.iter().count());
        C::from_exact(len, |writer| {
            for (x, y) in self.zip.a.iter().zip(self.zip.b.iter()) {
                let _ = writer.push((self.f)(x, y));
            }
        })
    }
}

pub struct Zip3<
    'a,
    'b,
    'c,
    S1: Storage,
    L1: Layout,
    S2: Storage,
    L2: Layout,
    S3: Storage,
    L3: Layout,
> {
    a: &'a ArrayBase<S1, L1>,
    b: &'b ArrayBase<S2, L2>,
    c: &'c ArrayBase<S3, L3>,
}

impl<S1: Storage, L1: Layout, S2: Storage, L2: Layout, S3: Storage, L3: Layout> fmt::Debug
    for Zip3<'_, '_, '_, S1, L1, S2, L2, S3, L3>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Zip3").finish_non_exhaustive()
    }
}

impl<'a, 'b, 'c, S1: Storage, L1: Layout, S2: Storage, L2: Layout, S3: Storage, L3: Layout>
    Zip3<'a, 'b, 'c, S1, L1, S2, L2, S3, L3>
{
    #[must_use]
    pub fn try_new(
        a: &'a ArrayBase<S1, L1>,
        b: &'b ArrayBase<S2, L2>,
        c: &'c ArrayBase<S3, L3>,
    ) -> Option<Self> {
        (shapes_match(a.layout(), b.layout()) && shapes_match(a.layout(), c.layout()))
            .then_some(Self { a, b, c })
    }
}

impl<'a, 'b, 'c, S1, L1, S2, L2, S3, L3> Zip3<'a, 'b, 'c, S1, L1, S2, L2, S3, L3>
where
    S1: ContiguousMemory,
    L1: AffineTraversal,
    S2: ContiguousMemory,
    L2: AffineTraversal,
    S3: ContiguousMemory,
    L3: AffineTraversal,
{
    pub fn for_each<F>(&self, mut f: F)
    where
        F: FnMut(&S1::Elem, &S2::Elem, &S3::Elem),
    {
        self.reduce_inner((), |(), x, y, z| f(x, y, z));
    }

    #[must_use]
    pub fn reduce<B, F>(&self, init: B, f: F) -> B
    where
        F: FnMut(B, &S1::Elem, &S2::Elem, &S3::Elem) -> B,
    {
        self.reduce_inner(init, f)
    }

    fn reduce_inner<B, F>(&self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &S1::Elem, &S2::Elem, &S3::Elem) -> B,
    {
        let s1 = self.a.storage().as_slice();
        let s2 = self.b.storage().as_slice();
        let s3 = self.c.storage().as_slice();
        if let Some(p1) = self.a.layout().ordered_plan()
            && let Some(p2) = self.b.layout().ordered_plan()
            && let Some(p3) = self.c.layout().ordered_plan()
            && let Some(mut zip_plan) = align_three_plans(
                p1.base_offset(),
                p1.axes(),
                p2.base_offset(),
                p2.axes(),
                p3.base_offset(),
                p3.axes(),
            )
            && optimize_unordered(&mut zip_plan).is_some()
            && let Some(validated) = validate_zip_plan(
                [s1.len(), s2.len(), s3.len()],
                [
                    *self.a.zero_position(),
                    *self.b.zero_position(),
                    *self.c.zero_position(),
                ],
                &zip_plan,
            )
        {
            return fold_validated_3(s1, s2, s3, validated, init, f);
        }

        self.a
            .iter()
            .zip(self.b.iter())
            .zip(self.c.iter())
            .fold(init, |acc, ((x, y), z)| f(acc, x, y, z))
    }

    #[must_use]
    pub fn fold<B, F>(&self, init: B, mut f: F) -> B
    where
        F: FnMut(B, &S1::Elem, &S2::Elem, &S3::Elem) -> B,
    {
        let s1 = self.a.storage().as_slice();
        let s2 = self.b.storage().as_slice();
        let s3 = self.c.storage().as_slice();
        if let Some(p1) = self.a.layout().ordered_plan()
            && let Some(p2) = self.b.layout().ordered_plan()
            && let Some(p3) = self.c.layout().ordered_plan()
            && let Some(mut zip_plan) = align_three_plans(
                p1.base_offset(),
                p1.axes(),
                p2.base_offset(),
                p2.axes(),
                p3.base_offset(),
                p3.axes(),
            )
        {
            coalesce_zip_axes(&mut zip_plan.axes);
            if let Some(validated) = validate_zip_plan(
                [s1.len(), s2.len(), s3.len()],
                [
                    *self.a.zero_position(),
                    *self.b.zero_position(),
                    *self.c.zero_position(),
                ],
                &zip_plan,
            ) {
                return fold_validated_3(s1, s2, s3, validated, init, f);
            }
        }

        self.a
            .iter()
            .zip(self.b.iter())
            .zip(self.c.iter())
            .fold(init, |acc, ((x, y), z)| f(acc, x, y, z))
    }

    #[must_use]
    pub const fn map<U, F>(self, f: F) -> Zip3Map<'a, 'b, 'c, S1, L1, S2, L2, S3, L3, F>
    where
        F: FnMut(&S1::Elem, &S2::Elem, &S3::Elem) -> U,
    {
        Zip3Map { zip: self, f }
    }
}

pub struct Zip3Map<
    'a,
    'b,
    'c,
    S1: Storage,
    L1: Layout,
    S2: Storage,
    L2: Layout,
    S3: Storage,
    L3: Layout,
    F,
> {
    zip: Zip3<'a, 'b, 'c, S1, L1, S2, L2, S3, L3>,
    f: F,
}

impl<S1: Storage, L1: Layout, S2: Storage, L2: Layout, S3: Storage, L3: Layout, F> fmt::Debug
    for Zip3Map<'_, '_, '_, S1, L1, S2, L2, S3, L3, F>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Zip3Map").finish_non_exhaustive()
    }
}

impl<S1, L1, S2, L2, S3, L3, U, F> Zip3Map<'_, '_, '_, S1, L1, S2, L2, S3, L3, F>
where
    S1: ContiguousMemory,
    L1: AffineTraversal,
    S2: ContiguousMemory,
    L2: AffineTraversal,
    S3: ContiguousMemory,
    L3: AffineTraversal,
    F: FnMut(&S1::Elem, &S2::Elem, &S3::Elem) -> U,
{
    #[must_use]
    pub fn collect<C: FromArray<U>>(mut self) -> C {
        let s1 = self.zip.a.storage().as_slice();
        let s2 = self.zip.b.storage().as_slice();
        let s3 = self.zip.c.storage().as_slice();
        if let Some(p1) = self.zip.a.layout().ordered_plan()
            && let Some(p2) = self.zip.b.layout().ordered_plan()
            && let Some(p3) = self.zip.c.layout().ordered_plan()
            && let Some(mut zip_plan) = align_three_plans(
                p1.base_offset(),
                p1.axes(),
                p2.base_offset(),
                p2.axes(),
                p3.base_offset(),
                p3.axes(),
            )
        {
            coalesce_zip_axes(&mut zip_plan.axes);
            if let Some(validated) = validate_zip_plan(
                [s1.len(), s2.len(), s3.len()],
                [
                    *self.zip.a.zero_position(),
                    *self.zip.b.zero_position(),
                    *self.zip.c.zero_position(),
                ],
                &zip_plan,
            ) {
                return collect_validated_3(s1, s2, s3, validated, self.f);
            }
        }

        let len = self
            .zip
            .a
            .shape()
            .size()
            .unwrap_or_else(|| self.zip.a.iter().count());
        C::from_exact(len, |writer| {
            for ((x, y), z) in self
                .zip
                .a
                .iter()
                .zip(self.zip.b.iter())
                .zip(self.zip.c.iter())
            {
                let _ = writer.push((self.f)(x, y, z));
            }
        })
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn validated_zip2_1d_is_sound() {
        let len1: usize = kani::any();
        let len2: usize = kani::any();
        kani::assume(len1 <= 4);
        kani::assume(len2 <= 4);
        let d1 = [1_u8, 2, 3, 4];
        let d2 = [1_u8, 2, 3, 4];
        let s1 = &d1[..len1];
        let s2 = &d2[..len2];

        let z1: usize = kani::any();
        let z2: usize = kani::any();
        kani::assume(z1 <= 4);
        kani::assume(z2 <= 4);
        let b1: isize = kani::any();
        let b2: isize = kani::any();
        kani::assume((-2..=2).contains(&b1));
        kani::assume((-2..=2).contains(&b2));
        let len: usize = kani::any();
        kani::assume(len <= 4);
        let st1: isize = kani::any();
        let st2: isize = kani::any();
        kani::assume((-2..=2).contains(&st1));
        kani::assume((-2..=2).contains(&st2));

        let axes = [ZipAxis {
            len,
            strides: [st1, st2],
        }];
        if let Some((sp1, tl1)) = validate_zip_axis_bounds(s1.len(), z1, b1, &axes, 0)
            && let Some((sp2, tl2)) = validate_zip_axis_bounds(s2.len(), z2, b2, &axes, 1)
        {
            assert!(tl1 == tl2);
            let validated = ValidatedZip {
                start_pos: [sp1, sp2],
                total_len: tl1,
                axes: &axes,
            };
            let count = fold_validated_2(s1, s2, validated, 0_usize, |acc, &x, &y| {
                acc + usize::from(x > 0 && y > 0)
            });
            assert!(count == tl1);
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn validated_zip2_2d_is_sound() {
        let len1: usize = kani::any();
        let len2: usize = kani::any();
        kani::assume(len1 <= 4);
        kani::assume(len2 <= 4);
        let d1 = [1_u8; 4];
        let d2 = [2_u8; 4];
        let s1 = &d1[..len1];
        let s2 = &d2[..len2];

        let z1: usize = kani::any();
        let z2: usize = kani::any();
        kani::assume(z1 <= 4);
        kani::assume(z2 <= 4);
        let l0: usize = kani::any();
        let l1: usize = kani::any();
        kani::assume(l0 <= 2);
        kani::assume(l1 <= 2);
        let a0: isize = kani::any();
        let b0: isize = kani::any();
        let a1: isize = kani::any();
        let b1: isize = kani::any();
        kani::assume((-2..=2).contains(&a0));
        kani::assume((-2..=2).contains(&b0));
        kani::assume((-2..=2).contains(&a1));
        kani::assume((-2..=2).contains(&b1));

        let axes = [
            ZipAxis {
                len: l0,
                strides: [a0, b0],
            },
            ZipAxis {
                len: l1,
                strides: [a1, b1],
            },
        ];
        if let Some((sp1, tl1)) = validate_zip_axis_bounds(s1.len(), z1, 0, &axes, 0)
            && let Some((sp2, tl2)) = validate_zip_axis_bounds(s2.len(), z2, 0, &axes, 1)
        {
            assert!(tl1 == tl2);
            let validated = ValidatedZip {
                start_pos: [sp1, sp2],
                total_len: tl1,
                axes: &axes,
            };
            let sum = fold_validated_2(s1, s2, validated, 0_usize, |acc, &x, &y| {
                acc + usize::from(x) + usize::from(y)
            });
            assert!(sum == tl1 * 3);
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn validated_zip3_1d_is_sound() {
        let len1: usize = kani::any();
        let len2: usize = kani::any();
        let len3: usize = kani::any();
        kani::assume(len1 <= 3);
        kani::assume(len2 <= 3);
        kani::assume(len3 <= 3);
        let d1 = [1_u8; 3];
        let d2 = [2_u8; 3];
        let d3 = [3_u8; 3];
        let s1 = &d1[..len1];
        let s2 = &d2[..len2];
        let s3 = &d3[..len3];

        let z1: usize = kani::any();
        let z2: usize = kani::any();
        let z3: usize = kani::any();
        kani::assume(z1 <= 3);
        kani::assume(z2 <= 3);
        kani::assume(z3 <= 3);
        let len: usize = kani::any();
        kani::assume(len <= 3);
        let st1: isize = kani::any();
        let st2: isize = kani::any();
        let st3: isize = kani::any();
        kani::assume((-1..=1).contains(&st1));
        kani::assume((-1..=1).contains(&st2));
        kani::assume((-1..=1).contains(&st3));

        let axes = [ZipAxis {
            len,
            strides: [st1, st2, st3],
        }];
        if let Some((sp1, tl1)) = validate_zip_axis_bounds(s1.len(), z1, 0, &axes, 0)
            && let Some((sp2, tl2)) = validate_zip_axis_bounds(s2.len(), z2, 0, &axes, 1)
            && let Some((sp3, tl3)) = validate_zip_axis_bounds(s3.len(), z3, 0, &axes, 2)
        {
            assert!(tl1 == tl2 && tl2 == tl3);
            let validated = ValidatedZip {
                start_pos: [sp1, sp2, sp3],
                total_len: tl1,
                axes: &axes,
            };
            let sum = fold_validated_3(s1, s2, s3, validated, 0_usize, |acc, &x, &y, &z| {
                acc + usize::from(x) + usize::from(y) + usize::from(z)
            });
            assert!(sum == tl1 * 6);
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn zip2_collect_vec_is_sound() {
        let len: usize = kani::any();
        kani::assume(len <= 4);
        let d1 = [1_u8, 2, 3, 4];
        let d2 = [10_u8, 20, 30, 40];
        let s1 = &d1[..len];
        let s2 = &d2[..len];
        let axes = [ZipAxis {
            len,
            strides: [1, 1],
        }];
        if let Some((sp1, tl1)) = validate_zip_axis_bounds(s1.len(), 0, 0, &axes, 0)
            && let Some((sp2, tl2)) = validate_zip_axis_bounds(s2.len(), 0, 0, &axes, 1)
        {
            assert!(tl1 == tl2);
            let validated = ValidatedZip {
                start_pos: [sp1, sp2],
                total_len: tl1,
                axes: &axes,
            };
            let out: Vec<u16> =
                collect_validated_2(s1, s2, validated, |&x, &y| u16::from(x) + u16::from(y));
            assert!(out.len() == len);
        }
    }
}
