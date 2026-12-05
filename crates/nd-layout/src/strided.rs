#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::{
    AxisSlice, IndexSpace, InvertAxis, Layout, MemoryRuns, Ranked, ReorderAxes, Shape, ShapeN,
    SliceAxis, SplitAxis, SplitLayouts, Strided, Strides, StridesN, WithAxisLen, WithAxisStride,
};
#[cfg(feature = "alloc")]
use crate::{ShapeDyn, StridesDyn};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StridedLayout<Sh, St> {
    shape: Sh,
    strides: St,
    offset_bounds: Option<(isize, isize)>,
}

pub type StridedLayoutN<const N: usize> = StridedLayout<ShapeN<N>, StridesN<N>>;

#[cfg(feature = "alloc")]
pub type StridedLayoutDyn = StridedLayout<ShapeDyn, StridesDyn>;

impl<Sh, St> StridedLayout<Sh, St>
where
    Sh: Shape,
    St: Strides<NDim = Sh::NDim>,
{
    #[must_use]
    pub fn try_new(shape: Sh, strides: St) -> Option<Self> {
        if shape.ndim() != strides.ndim() {
            return None;
        }
        let offset_bounds = if shape.iter().any(|len| len == 0) {
            None
        } else {
            Some(compute_offset_bounds(&shape, &strides)?)
        };
        Some(Self {
            shape,
            strides,
            offset_bounds,
        })
    }
}

impl<const N: usize> StridedLayoutN<N> {
    #[must_use]
    pub fn memory_runs(&self) -> Option<MemoryRuns<N>> {
        MemoryRuns::new(self)
    }
}

#[derive(Debug, Clone)]
pub struct StridedOffsets<const N: usize> {
    shape: ShapeN<N>,
    strides: [isize; N],
    index: Option<[usize; N]>,
    offset: isize,
}

impl<const N: usize> StridedOffsets<N> {
    fn new(layout: &StridedLayoutN<N>) -> Self {
        let index = layout
            .shape
            .as_array()
            .iter()
            .all(|len| *len > 0)
            .then_some([0; N]);
        Self {
            shape: layout.shape,
            strides: layout.strides.into_array(),
            index,
            offset: 0,
        }
    }
}

impl<const N: usize> Iterator for StridedOffsets<N> {
    type Item = isize;

    fn next(&mut self) -> Option<Self::Item> {
        let mut index = self.index?;
        let current = self.offset;
        self.index = advance_offsets(
            self.shape.as_slice(),
            &self.strides,
            &mut index,
            &mut self.offset,
        )
        .then_some(index);
        Some(current)
    }

    fn fold<Acc, G>(self, init: Acc, f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        let Some(mut index) = self.index else {
            return init;
        };
        fold_strided_offsets(
            self.shape.as_slice(),
            &self.strides,
            &mut index,
            self.offset,
            init,
            f,
        )
    }
}

#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct StridedOffsetsDyn<'a> {
    shape: &'a [usize],
    strides: &'a [isize],
    index: Option<Vec<usize>>,
    offset: isize,
}

#[cfg(feature = "alloc")]
impl<'a> StridedOffsetsDyn<'a> {
    fn new(layout: &'a StridedLayoutDyn) -> Self {
        let shape = layout.shape.as_slice();
        let strides = layout.strides.as_slice();
        let index = shape
            .iter()
            .all(|len| *len > 0)
            .then(|| vec![0_usize; shape.len()]);
        Self {
            shape,
            strides,
            index,
            offset: 0,
        }
    }
}

#[cfg(feature = "alloc")]
impl Iterator for StridedOffsetsDyn<'_> {
    type Item = isize;

    fn next(&mut self) -> Option<Self::Item> {
        let index = self.index.as_mut()?;
        let current = self.offset;
        if !advance_offsets(self.shape, self.strides, index, &mut self.offset) {
            self.index = None;
        }
        Some(current)
    }

    fn fold<Acc, G>(self, init: Acc, f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        let Some(mut index) = self.index else {
            return init;
        };
        fold_strided_offsets(self.shape, self.strides, &mut index, self.offset, init, f)
    }
}

fn fold_strided_offsets<Acc, G>(
    shape: &[usize],
    strides: &[isize],
    index: &mut [usize],
    mut offset: isize,
    init: Acc,
    mut f: G,
) -> Acc
where
    G: FnMut(Acc, isize) -> Acc,
{
    let mut accum = init;
    let Some((&last_len, _)) = shape.split_last() else {
        return f(accum, offset);
    };
    let Some((&last_stride, _)) = strides.split_last() else {
        unreachable!()
    };
    let Some((&first_elem, _)) = index.split_last() else {
        unreachable!()
    };

    let mut outer_end = shape.len() - 1;
    let mut inner_len = last_len;
    let mut inner_stride = last_stride;
    if first_elem == 0 {
        while outer_end > 0 {
            let axis = outer_end - 1;
            let Some(&axis_idx) = index.get(axis) else {
                unreachable!()
            };
            if axis_idx != 0 {
                break;
            }
            let Some(&axis_len) = shape.get(axis) else {
                unreachable!()
            };
            let Some(&axis_stride) = strides.get(axis) else {
                unreachable!()
            };
            if inner_len == 1 {
                inner_len = axis_len;
                inner_stride = axis_stride;
                outer_end = axis;
            } else if axis_len == 1 {
                outer_end = axis;
            } else if isize::try_from(inner_len)
                .ok()
                .and_then(|len| len.checked_mul(inner_stride))
                == Some(axis_stride)
                && let Some(merged_len) = inner_len.checked_mul(axis_len)
            {
                inner_len = merged_len;
                outer_end = axis;
            } else {
                break;
            }
        }
    }

    let row_start = if first_elem == 0 {
        offset
    } else {
        offset.wrapping_sub(first_elem.cast_signed().wrapping_mul(inner_stride))
    };
    let first_remaining = inner_len - first_elem;
    for _ in 0..first_remaining {
        accum = f(accum, offset);
        offset = offset.wrapping_add(inner_stride);
    }

    if outer_end == 0 {
        return accum;
    }

    let Some(outer_shape) = shape.get(..outer_end) else {
        unreachable!()
    };
    let Some(outer_strides) = strides.get(..outer_end) else {
        unreachable!()
    };
    let Some(outer_index) = index.get_mut(..outer_end) else {
        unreachable!()
    };

    offset = row_start;
    while advance_offsets(outer_shape, outer_strides, outer_index, &mut offset) {
        let current_row_start = offset;
        for _ in 0..inner_len {
            accum = f(accum, offset);
            offset = offset.wrapping_add(inner_stride);
        }
        offset = current_row_start;
    }
    accum
}

fn advance_offsets(
    shape: &[usize],
    strides: &[isize],
    index: &mut [usize],
    offset: &mut isize,
) -> bool {
    for ((value, len), stride) in index
        .iter_mut()
        .rev()
        .zip(shape.iter().rev())
        .zip(strides.iter().rev())
    {
        if let Some(incremented) = value.checked_add(1)
            && incremented < *len
        {
            *value = incremented;
            *offset = offset.wrapping_add(*stride);
            return true;
        }
        let reset = (*value).cast_signed().wrapping_mul(*stride);
        *offset = offset.wrapping_sub(reset);
        *value = 0;
    }
    false
}

fn compute_offset_bounds<Sh: Shape, St: Strides>(
    shape: &Sh,
    strides: &St,
) -> Option<(isize, isize)> {
    let mut min = 0_isize;
    let mut max = 0_isize;
    for (len, stride) in shape.iter().zip(strides.iter()) {
        let steps = len.checked_sub(1)?;
        if steps == 0 || stride == 0 {
            continue;
        }
        let steps = isize::try_from(steps).ok()?;
        let span = steps.checked_mul(stride)?;
        if stride > 0 {
            max = max.checked_add(span)?;
        } else {
            min = min.checked_add(span)?;
        }
    }
    Some((min, max))
}

fn add_axis_bounds(bounds: (isize, isize), len: usize, stride: isize) -> Option<(isize, isize)> {
    let (mut min, mut max) = bounds;
    let steps = len.checked_sub(1)?;
    if steps > 0 && stride != 0 {
        let span = isize::try_from(steps).ok()?.checked_mul(stride)?;
        if stride > 0 {
            max = max.checked_add(span)?;
        } else {
            min = min.checked_add(span)?;
        }
    }
    Some((min, max))
}

fn update_bounds_for_axis(
    bounds: (isize, isize),
    old_len: usize,
    old_stride: isize,
    new_len: usize,
    new_stride: isize,
) -> Option<(isize, isize)> {
    let (mut min, mut max) = bounds;
    let old_steps = old_len.checked_sub(1)?;
    if old_steps > 0 && old_stride != 0 {
        let old_span = isize::try_from(old_steps).ok()?.checked_mul(old_stride)?;
        if old_stride > 0 {
            max = max.checked_sub(old_span)?;
        } else {
            min = min.checked_sub(old_span)?;
        }
    }

    add_axis_bounds((min, max), new_len, new_stride)
}

fn checked_offset_in_bounds(shape: &[usize], strides: &[isize], index: &[usize]) -> Option<isize> {
    if index.len() != shape.len() {
        return None;
    }
    let mut offset = 0_isize;
    for ((&position, &len), &stride) in index.iter().zip(shape).zip(strides) {
        if position >= len {
            return None;
        }
        offset = offset.wrapping_add(position.cast_signed().wrapping_mul(stride));
    }
    Some(offset)
}

fn unchecked_offset(strides: &[isize], index: &[usize]) -> isize {
    let mut offset = 0_isize;
    for (&position, &stride) in index.iter().zip(strides) {
        offset = offset.wrapping_add(position.cast_signed().wrapping_mul(stride));
    }
    offset
}

fn forward_contiguous_len<S: Shape + ?Sized>(shape: &S, strides: &[isize]) -> Option<usize> {
    let len = shape.size()?;
    let ndim = shape.ndim();
    if len == 0 || ndim == 0 {
        return Some(len);
    }

    let mut inner_len = 1_usize;
    for axis in (0..ndim).rev() {
        let axis_len = shape.axis_len(axis)?;
        if axis_len > 1 {
            let expected = isize::try_from(inner_len).ok()?;
            if strides.get(axis).copied()? != expected {
                return None;
            }
        }
        inner_len = inner_len.checked_mul(axis_len)?;
    }
    Some(len)
}

fn reverse_order_is_unique(shape: &[usize], strides: &[isize]) -> Option<bool> {
    let mut previous_offsets = 0_usize;
    for (&len, &raw_stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if len == 0 {
            return Some(true);
        }
        if len == 1 {
            continue;
        }
        let stride = raw_stride.unsigned_abs();
        if stride <= previous_offsets {
            return None;
        }
        let next_offsets = (len - 1)
            .checked_mul(stride)
            .and_then(|span| previous_offsets.checked_add(span))?;
        previous_offsets = next_offsets;
    }
    Some(true)
}

fn check_sorted_active_axes(active: &mut [(usize, usize)]) -> bool {
    for sorted in 1..active.len() {
        let mut idx = sorted;
        while idx > 0 {
            let Some(&current) = active.get(idx) else {
                unreachable!()
            };
            let Some(&previous) = active.get(idx - 1) else {
                unreachable!()
            };
            if current.0 >= previous.0 {
                break;
            }
            active.swap(idx, idx - 1);
            idx -= 1;
        }
    }

    let mut previous_offsets = 0_usize;
    for &(stride, len) in active.iter() {
        if stride <= previous_offsets {
            return false;
        }
        let Some(axis_offsets) = (len - 1).checked_mul(stride) else {
            return false;
        };
        let Some(next_offsets) = previous_offsets.checked_add(axis_offsets) else {
            return false;
        };
        previous_offsets = next_offsets;
    }
    true
}

fn conservative_uniqueness_fixed<const N: usize>(shape: &ShapeN<N>, strides: &[isize; N]) -> bool {
    let shape_slice = shape.as_slice();
    if let Some(unique) = reverse_order_is_unique(shape_slice, strides) {
        return unique;
    }
    let mut active = [(0_usize, 0_usize); N];
    let mut count = 0_usize;
    for (&len, &raw_stride) in shape_slice.iter().zip(strides.iter()) {
        if len == 0 {
            return true;
        }
        if len > 1 {
            if let Some(slot) = active.get_mut(count) {
                *slot = (raw_stride.unsigned_abs(), len);
            }
            count += 1;
        }
    }
    let Some(used) = active.get_mut(..count) else {
        unreachable!()
    };
    check_sorted_active_axes(used)
}

#[cfg(feature = "alloc")]
fn conservative_uniqueness_dyn(shape: &[usize], strides: &[isize]) -> bool {
    if let Some(unique) = reverse_order_is_unique(shape, strides) {
        return unique;
    }
    if shape.len() <= 8 {
        let mut active = [(0_usize, 0_usize); 8];
        let mut count = 0_usize;
        for (&len, &raw_stride) in shape.iter().zip(strides.iter()) {
            if len == 0 {
                return true;
            }
            if len > 1 {
                if let Some(slot) = active.get_mut(count) {
                    *slot = (raw_stride.unsigned_abs(), len);
                }
                count += 1;
            }
        }
        let Some(used) = active.get_mut(..count) else {
            unreachable!()
        };
        return check_sorted_active_axes(used);
    }
    let mut active = Vec::with_capacity(shape.len());
    for (&len, &raw_stride) in shape.iter().zip(strides.iter()) {
        if len == 0 {
            return true;
        }
        if len > 1 {
            active.push((raw_stride.unsigned_abs(), len));
        }
    }
    check_sorted_active_axes(&mut active)
}

impl<Sh, St> Ranked for StridedLayout<Sh, St>
where
    Sh: Shape,
    St: Strides<NDim = Sh::NDim>,
{
    type NDim = Sh::NDim;

    fn ndim(&self) -> usize {
        self.shape.ndim()
    }
}

impl<Sh, St> IndexSpace for StridedLayout<Sh, St>
where
    Sh: IndexSpace + Shape,
    St: Strides<NDim = Sh::NDim>,
{
    type Shape = Sh;
    type Index = Sh::Index;

    fn shape(&self) -> &Self::Shape {
        &self.shape
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.shape.contains(index)
    }
}

impl<const N: usize> Layout for StridedLayoutN<N> {
    type Offsets<'a>
        = StridedOffsets<N>
    where
        Self: 'a;

    fn offset(&self, index: &Self::Index) -> Option<isize> {
        checked_offset_in_bounds(self.shape.as_slice(), self.strides.as_slice(), index)
    }

    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        unchecked_offset(self.strides.as_slice(), index)
    }

    fn offset_bounds(&self) -> Option<(isize, isize)> {
        self.offset_bounds
    }

    fn is_unique(&self) -> bool {
        conservative_uniqueness_fixed(&self.shape, self.strides.as_array())
    }

    fn forward_contiguous_len(&self) -> Option<usize> {
        forward_contiguous_len(&self.shape, self.strides.as_slice())
    }

    fn offsets(&self) -> Self::Offsets<'_> {
        StridedOffsets::new(self)
    }
}

#[cfg(feature = "alloc")]
impl Layout for StridedLayoutDyn {
    type Offsets<'a>
        = StridedOffsetsDyn<'a>
    where
        Self: 'a;

    fn offset(&self, index: &Self::Index) -> Option<isize> {
        checked_offset_in_bounds(self.shape.as_slice(), self.strides.as_slice(), index)
    }

    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        unchecked_offset(self.strides.as_slice(), index)
    }

    fn offset_bounds(&self) -> Option<(isize, isize)> {
        self.offset_bounds
    }

    fn is_unique(&self) -> bool {
        conservative_uniqueness_dyn(self.shape.as_slice(), self.strides.as_slice())
    }

    fn forward_contiguous_len(&self) -> Option<usize> {
        forward_contiguous_len(&self.shape, self.strides.as_slice())
    }

    fn offsets(&self) -> Self::Offsets<'_> {
        StridedOffsetsDyn::new(self)
    }
}

impl<Sh, St> Strided for StridedLayout<Sh, St>
where
    Self: Layout<Shape = Sh>,
    Sh: IndexSpace + Shape,
    St: Strides<NDim = Sh::NDim>,
{
    type Strides = St;

    fn strides(&self) -> &Self::Strides {
        &self.strides
    }
}

impl<Sh, St> ReorderAxes for StridedLayout<Sh, St>
where
    Sh: Shape + ReorderAxes,
    Sh::Reversed: Shape<NDim = Sh::NDim>,
    Sh::Swapped: Shape<NDim = Sh::NDim>,
    Sh::Permuted: Shape<NDim = Sh::NDim>,
    St: Strides<NDim = Sh::NDim> + ReorderAxes,
    St::Reversed: Strides<NDim = Sh::NDim>,
    St::Swapped: Strides<NDim = Sh::NDim>,
    St::Permuted: Strides<NDim = Sh::NDim>,
{
    type Reversed = StridedLayout<Sh::Reversed, St::Reversed>;
    type Swapped = StridedLayout<Sh::Swapped, St::Swapped>;
    type Permuted = StridedLayout<Sh::Permuted, St::Permuted>;

    fn reverse_axes(self) -> Self::Reversed {
        StridedLayout {
            shape: self.shape.reverse_axes(),
            strides: self.strides.reverse_axes(),
            offset_bounds: self.offset_bounds,
        }
    }

    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Swapped> {
        let shape = self.shape.swap_axes(first, second)?;
        let strides = self.strides.swap_axes(first, second)?;
        Some(StridedLayout {
            shape,
            strides,
            offset_bounds: self.offset_bounds,
        })
    }

    fn permute_axes(self, order: &[usize]) -> Option<Self::Permuted> {
        let shape = self.shape.permute_axes(order)?;
        let strides = self.strides.permute_axes(order)?;
        Some(StridedLayout {
            shape,
            strides,
            offset_bounds: self.offset_bounds,
        })
    }
}

impl<Sh, St> InvertAxis for StridedLayout<Sh, St>
where
    Self: Layout,
    Sh: Shape,
    St: Strides<NDim = Sh::NDim> + WithAxisStride,
    StridedLayout<Sh, St::Updated>: Layout,
{
    type Inverted = StridedLayout<Sh, St::Updated>;

    fn invert_axis(self, axis: usize) -> Option<(Self::Inverted, isize)> {
        let len = self.shape.axis_len(axis)?;
        let stride = self.strides.axis_stride(axis)?;

        if len <= 1 || self.offset_bounds.is_none() {
            let strides = self.strides.with_axis_stride(axis, stride)?;
            return Some((
                StridedLayout {
                    shape: self.shape,
                    strides,
                    offset_bounds: self.offset_bounds,
                },
                0,
            ));
        }

        let steps = len.checked_sub(1)?;
        let steps = isize::try_from(steps).ok()?;
        let translation = steps.checked_mul(stride)?;
        let inverted_stride = stride.checked_neg()?;
        let (min, max) = self.offset_bounds?;
        let offset_bounds = Some((min.checked_sub(translation)?, max.checked_sub(translation)?));
        let strides = self.strides.with_axis_stride(axis, inverted_stride)?;

        Some((
            StridedLayout {
                shape: self.shape,
                strides,
                offset_bounds,
            },
            translation,
        ))
    }
}

impl<Sh, St> SliceAxis for StridedLayout<Sh, St>
where
    Self: Layout,
    Sh: Shape + WithAxisLen + Clone,
    St: Strides<NDim = Sh::NDim> + WithAxisStride + Clone,
    StridedLayout<Sh::Updated, St::Updated>: Layout,
{
    type Sliced = StridedLayout<Sh::Updated, St::Updated>;

    fn slice_axis(self, axis: usize, slice: AxisSlice) -> Option<(Self::Sliced, isize)> {
        let axis_len = self.shape.axis_len(axis)?;
        let old_stride = self.strides.axis_stride(axis)?;
        let end = slice.end().unwrap_or(axis_len);
        if end > axis_len || slice.start() > end {
            return None;
        }

        let span = end.checked_sub(slice.start())?;
        let step = slice.step();
        let abs_step = step.unsigned_abs();
        let new_len = if span == 0 {
            0
        } else if abs_step == 1 {
            span
        } else {
            span.div_ceil(abs_step)
        };

        let result_empty = new_len == 0 || self.offset_bounds.is_none();
        let (new_stride, translation, offset_bounds) = if result_empty {
            (old_stride, 0, None)
        } else {
            let first = if step > 0 {
                slice.start()
            } else {
                end.checked_sub(1)?
            };
            let first_isize = isize::try_from(first).ok()?;
            let translation = first_isize.checked_mul(old_stride)?;
            let new_stride = if new_len <= 1 {
                old_stride
            } else {
                old_stride.checked_mul(step)?
            };
            let bounds = update_bounds_for_axis(
                self.offset_bounds?,
                axis_len,
                old_stride,
                new_len,
                new_stride,
            )?;
            (new_stride, translation, Some(bounds))
        };

        let shape = self.shape.with_axis_len(axis, new_len)?;
        let strides = self.strides.with_axis_stride(axis, new_stride)?;

        Some((
            StridedLayout {
                shape,
                strides,
                offset_bounds,
            },
            translation,
        ))
    }

    fn split_at(self, axis: usize, index: usize) -> Option<SplitLayouts<Self::Sliced>> {
        let axis_len = self.shape.axis_len(axis)?;
        if index > axis_len {
            return None;
        }
        let stride = self.strides.axis_stride(axis)?;
        let left_len = index;
        let right_len = axis_len - index;

        let (left_bounds, right_bounds, right_translation) =
            if let Some((mut base_min, mut base_max)) = self.offset_bounds {
                let old_steps = axis_len.checked_sub(1)?;
                if old_steps > 0 && stride != 0 {
                    let old_span = isize::try_from(old_steps).ok()?.checked_mul(stride)?;
                    if stride > 0 {
                        base_max = base_max.checked_sub(old_span)?;
                    } else {
                        base_min = base_min.checked_sub(old_span)?;
                    }
                }

                let left_bounds = if left_len == 0 {
                    None
                } else {
                    Some(add_axis_bounds((base_min, base_max), left_len, stride)?)
                };
                let (right_bounds, right_translation) = if right_len == 0 {
                    (None, 0)
                } else {
                    let translation = isize::try_from(index).ok()?.checked_mul(stride)?;
                    let bounds = add_axis_bounds((base_min, base_max), right_len, stride)?;
                    (Some(bounds), translation)
                };
                (left_bounds, right_bounds, right_translation)
            } else {
                (None, None, 0)
            };

        let left_shape = self.shape.clone().with_axis_len(axis, left_len)?;
        let left_strides = self.strides.clone().with_axis_stride(axis, stride)?;
        let right_shape = self.shape.with_axis_len(axis, right_len)?;
        let right_strides = self.strides.with_axis_stride(axis, stride)?;

        Some(SplitLayouts::new(
            StridedLayout {
                shape: left_shape,
                strides: left_strides,
                offset_bounds: left_bounds,
            },
            StridedLayout {
                shape: right_shape,
                strides: right_strides,
                offset_bounds: right_bounds,
            },
            right_translation,
        ))
    }
}

impl<const N: usize> SplitAxis for StridedLayoutN<N> {
    type Origins = Self;
    type Body = Self;

    fn split_axis(self, axis: usize) -> Option<(Self::Origins, Self::Body)> {
        if axis >= N {
            return None;
        }

        let shape = self.shape.into_array();
        let mut origin_shape = shape;
        if let Some(len) = origin_shape.get_mut(axis) {
            *len = 1;
        }
        let mut body_shape = [1; N];
        if let Some((target, len)) = body_shape.get_mut(axis).zip(shape.get(axis)) {
            *target = *len;
        }

        let origins = Self::try_new(ShapeN::new(origin_shape), self.strides)?;
        let body = Self::try_new(ShapeN::new(body_shape), self.strides)?;
        Some((origins, body))
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;
    use crate::{IndexSpace, Layout};

    #[kani::proof]
    fn valid_indices_have_bounded_offsets_2d() {
        let lengths: [usize; 2] = kani::any();
        let strides: [isize; 2] = kani::any();
        let [x_len, y_len] = lengths;
        let [x_stride, y_stride] = strides;

        kani::assume(x_len > 0 && x_len <= 4);
        kani::assume(y_len > 0 && y_len <= 4);
        kani::assume((-4..=4).contains(&x_stride));
        kani::assume((-4..=4).contains(&y_stride));

        let shape = ShapeN::new([x_len, y_len]);
        if let Some(layout) = StridedLayout::try_new(shape, StridesN::new([x_stride, y_stride])) {
            let index: [usize; 2] = kani::any();
            kani::assume(layout.contains(&index));

            let checked = layout.offset(&index);
            assert!(checked.is_some());
            if let Some(checked) = checked {
                let unchecked = layout.offset_unchecked(&index);
                assert_eq!(unchecked, checked);
                if let Some((min, max)) = layout.offset_bounds() {
                    assert!(min <= checked && checked <= max);
                }
            }
        }
    }
}
