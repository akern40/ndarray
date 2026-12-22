use core::ops::Range;

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use nd_layout::{
    AffineAxis, AxisChunkPlan, AxisChunks, AxisRange, AxisStrides, AxisWindows, ExactChunks,
    Extent, InBounds, InBoundsPair, InBoundsTiles, IndexAxis, IndexOwned, IndexSpace, InsertAxis,
    InvertAxis, LaneLayout, Lanes, Layout, MergeAxes, Order, Ranked, ReorderAxes, ReorderShape,
    Reshape, ResizeAxis, Shape, ShapeN, SliceAxis, SplitAt, SplitAxis, SplitLayouts, StepAxis,
    TilePlan, Translate, Traverse, Windows,
};
#[cfg(feature = "alloc")]
use nd_layout::{ReshapeDyn, ShapeDyn};

#[cfg(feature = "alloc")]
use crate::StridesDyn;
use crate::strides::fill_contiguous_strides;
use crate::{Strides, StridesN};

pub trait Strided: Layout {
    type Strides: Strides<NDim = Self::NDim>;

    fn strides(&self) -> &Self::Strides;
}

impl<Sh, St> AxisStrides for StridedLayout<Sh, St>
where
    Self: Layout<Shape = Sh>,
    Sh: Shape,
    St: Strides<NDim = Sh::NDim>,
{
    #[inline]
    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.strides.axis_stride(axis)
    }
}

impl<Sh, St> Traverse for StridedLayout<Sh, St>
where
    Self: Layout<Shape = Sh>,
    Sh: Shape,
    St: Strides<NDim = Sh::NDim>,
{
}

impl<const N: usize> ExactChunks for StridedLayoutN<N> {
    type Outer = Self;
    type Chunk = Self;

    #[inline]
    fn exact_chunks_plan<P: Translate>(
        this: &InBounds<P, Self>,
        chunk_shape: &Self::Shape,
    ) -> Option<InBoundsTiles<P, Self, Self>> {
        this.try_derive(|layout| {
            let mut outer_shape = [0_usize; N];
            let mut outer_strides = [0_isize; N];
            let mut any_empty = false;
            for ((((&dim, &chunk_dim), &stride), out_dim), out_stride) in layout
                .shape
                .as_array()
                .iter()
                .zip(chunk_shape.as_array().iter())
                .zip(layout.strides.as_array().iter())
                .zip(outer_shape.iter_mut())
                .zip(outer_strides.iter_mut())
            {
                if chunk_dim == 0 {
                    return None;
                }
                let count = dim / chunk_dim;
                if count == 0 {
                    any_empty = true;
                }
                *out_dim = count;
                if count > 1 {
                    let chunk_step = isize::try_from(chunk_dim).ok()?;
                    *out_stride = chunk_step.checked_mul(stride)?;
                }
            }
            let outer = Self::try_new(ShapeN::new(outer_shape), StridesN::new(outer_strides))?;
            let inner_strides = if any_empty {
                StridesN::new([0_isize; N])
            } else {
                layout.strides
            };
            let inner = Self::try_new(*chunk_shape, inner_strides)?;
            Some((TilePlan::new(outer, inner), 0))
        })
    }
}

#[cfg(feature = "alloc")]
impl ExactChunks for StridedLayoutDyn {
    type Outer = Self;
    type Chunk = Self;

    fn exact_chunks_plan<P: Translate>(
        this: &InBounds<P, Self>,
        chunk_shape: &Self::Shape,
    ) -> Option<InBoundsTiles<P, Self, Self>> {
        this.try_derive(|layout| {
            if layout.shape.ndim() != chunk_shape.ndim() {
                return None;
            }
            let mut outer_shape = Vec::with_capacity(layout.shape.ndim());
            let mut outer_strides = Vec::with_capacity(layout.shape.ndim());
            let mut any_empty = false;
            for ((dim, chunk_dim), stride) in layout
                .shape
                .iter_lens()
                .zip(chunk_shape.iter_lens())
                .zip(layout.strides.iter_strides())
            {
                if chunk_dim == 0 {
                    return None;
                }
                let count = dim / chunk_dim;
                if count == 0 {
                    any_empty = true;
                }
                outer_shape.push(count);
                if count > 1 {
                    let chunk_step = isize::try_from(chunk_dim).ok()?;
                    outer_strides.push(chunk_step.checked_mul(stride)?);
                } else {
                    outer_strides.push(0);
                }
            }
            let outer =
                Self::try_new(ShapeDyn::from(outer_shape), StridesDyn::from(outer_strides))?;
            let inner = if any_empty {
                layout.clone()
            } else {
                Self::try_new(chunk_shape.clone(), layout.strides.clone())?
            };
            Some((TilePlan::new(outer, inner), 0))
        })
    }
}

impl<const N: usize> Windows for StridedLayoutN<N> {
    type Outer = Self;
    type Window = Self;

    #[inline]
    fn windows_plan<P: Translate>(
        this: &InBounds<P, Self>,
        window_shape: &Self::Shape,
    ) -> Option<InBoundsTiles<P, Self, Self>> {
        this.try_derive(|layout| {
            let mut outer_shape = [0_usize; N];
            let mut any_empty = false;
            for ((&dim, &win_dim), out_dim) in layout
                .shape
                .as_array()
                .iter()
                .zip(window_shape.as_array().iter())
                .zip(outer_shape.iter_mut())
            {
                if win_dim == 0 {
                    return None;
                }
                if win_dim > dim {
                    any_empty = true;
                    *out_dim = 0;
                } else {
                    *out_dim = dim - win_dim + 1;
                }
            }
            let (outer_extent, inner_extent, inner_strides) = if any_empty {
                (None, Some(Extent::ORIGIN), StridesN::new([0_isize; N]))
            } else {
                (
                    Some(axes_extent(&ShapeN::new(outer_shape), &layout.strides)?),
                    Some(axes_extent(window_shape, &layout.strides)?),
                    layout.strides,
                )
            };
            let outer = Self {
                shape: ShapeN::new(outer_shape),
                strides: layout.strides,
                extent: outer_extent,
            };
            let inner = Self {
                shape: *window_shape,
                strides: inner_strides,
                extent: inner_extent,
            };
            Some((TilePlan::new(outer, inner), 0))
        })
    }
}

#[cfg(feature = "alloc")]
impl Windows for StridedLayoutDyn {
    type Outer = Self;
    type Window = Self;

    fn windows_plan<P: Translate>(
        this: &InBounds<P, Self>,
        window_shape: &Self::Shape,
    ) -> Option<InBoundsTiles<P, Self, Self>> {
        this.try_derive(|layout| {
            if layout.shape.ndim() != window_shape.ndim() {
                return None;
            }
            let mut outer_shape = Vec::with_capacity(layout.shape.ndim());
            let mut any_empty = false;
            for (dim, win_dim) in layout.shape.iter_lens().zip(window_shape.iter_lens()) {
                if win_dim == 0 {
                    return None;
                }
                if win_dim > dim {
                    any_empty = true;
                    outer_shape.push(0);
                } else {
                    outer_shape.push(dim - win_dim + 1);
                }
            }
            let outer = Self::try_new(ShapeDyn::from(outer_shape), layout.strides.clone())?;
            let inner = if any_empty {
                layout.clone()
            } else {
                Self::try_new(window_shape.clone(), layout.strides.clone())?
            };
            Some((TilePlan::new(outer, inner), 0))
        })
    }
}

impl<Sh, St> AxisChunks for StridedLayout<Sh, St>
where
    Self: Layout<Shape = Sh>,
    Sh: ResizeAxis + Clone,
    St: Strides<NDim = Sh::NDim> + Clone,
{
    fn axis_chunks_plan<P: Translate>(
        this: &InBounds<P, Self>,
        axis: usize,
        chunk_size: usize,
    ) -> Option<InBounds<P, AxisChunkPlan<Self>>> {
        this.try_derive(|layout| {
            if chunk_size == 0 {
                return None;
            }
            let axis_len = layout.shape.axis_len(axis)?;
            let axis_stride = layout.strides.axis_stride(axis)?;
            if axis_len == 0 {
                return Some((AxisChunkPlan::new(0, layout.clone(), 0, None), 0));
            }

            let full_count = axis_len / chunk_size;
            let rem_len = axis_len % chunk_size;

            let full_chunk = if full_count > 0 {
                let full_shape = layout.shape.clone().resize_axis(axis, chunk_size)?;
                Self::try_new(full_shape, layout.strides.clone())?
            } else {
                layout.clone()
            };

            let chunk_stride = if full_count > 1 || (full_count == 1 && rem_len > 0) {
                isize::try_from(chunk_size).ok()?.checked_mul(axis_stride)?
            } else {
                0
            };

            let remainder = if rem_len > 0 {
                let rem_shape = layout.shape.clone().resize_axis(axis, rem_len)?;
                let rem_layout = Self::try_new(rem_shape, layout.strides.clone())?;
                let rem_offset = if full_count == 0 {
                    0
                } else {
                    isize::try_from(full_count)
                        .ok()?
                        .checked_mul(chunk_stride)?
                };
                Some((rem_layout, rem_offset))
            } else {
                None
            };

            Some((
                AxisChunkPlan::new(full_count, full_chunk, chunk_stride, remainder),
                0,
            ))
        })
    }
}

impl<Sh, St> AxisWindows for StridedLayout<Sh, St>
where
    Self: Layout<Shape = Sh>,
    Sh: ResizeAxis + Clone,
    St: Strides<NDim = Sh::NDim> + Clone,
{
    type Outer = LaneLayout;
    type Window = Self;

    #[inline]
    fn axis_windows_plan<P: Translate>(
        this: &InBounds<P, Self>,
        axis: usize,
        window_size: usize,
    ) -> Option<InBoundsTiles<P, Self::Outer, Self::Window>> {
        this.try_derive(|layout| {
            if window_size == 0 {
                return None;
            }
            let axis_len = layout.shape.axis_len(axis)?;
            let axis_stride = layout.strides.axis_stride(axis)?;
            if window_size > axis_len {
                let outer = LaneLayout::try_new(0, 0)?;
                return Some((TilePlan::new(outer, layout.clone()), 0));
            }
            let count = axis_len - window_size + 1;
            let outer = LaneLayout::try_new(count, axis_stride)?;
            let inner_shape = layout.shape.clone().resize_axis(axis, window_size)?;
            let inner = Self::try_new(inner_shape, layout.strides.clone())?;
            Some((TilePlan::new(outer, inner), 0))
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StridedLayout<Sh, St> {
    shape: Sh,
    strides: St,
    extent: Option<Extent>,
}

pub type StridedLayoutN<const N: usize> = StridedLayout<ShapeN<N>, StridesN<N>>;

#[cfg(feature = "alloc")]
pub type StridedLayoutDyn = StridedLayout<ShapeDyn, StridesDyn>;

impl<Sh, St> StridedLayout<Sh, St>
where
    Sh: Shape,
    St: Strides<NDim = Sh::NDim>,
{
    #[inline]
    pub fn try_new(shape: Sh, strides: St) -> Option<Self> {
        if shape.ndim() != strides.ndim() {
            return None;
        }
        let extent = if shape.iter_lens().any(|len| len == 0) {
            None
        } else {
            Some(axes_extent(&shape, &strides)?)
        };
        Some(Self {
            shape,
            strides,
            extent,
        })
    }
}

impl<const N: usize> StridedLayoutN<N> {
    pub fn row_major<S: Into<ShapeN<N>>>(shape: S) -> Option<Self> {
        Self::contiguous(shape, Order::RowMajor)
    }

    pub fn col_major<S: Into<ShapeN<N>>>(shape: S) -> Option<Self> {
        Self::contiguous(shape, Order::ColMajor)
    }

    pub fn contiguous<S: Into<ShapeN<N>>>(shape: S, order: Order) -> Option<Self> {
        let shape = shape.into();
        let mut strides = [0_isize; N];
        fill_contiguous_strides(shape.as_slice(), &mut strides, order)?;
        let extent = if shape.as_slice().contains(&0) {
            None
        } else {
            Some(contiguous_extent(shape.as_slice(), &strides, order)?)
        };
        Some(Self {
            shape,
            strides: StridesN::new(strides),
            extent,
        })
    }
}

#[cfg(feature = "alloc")]
impl StridedLayoutDyn {
    fn index_axis_into(self, axis: usize, index: usize) -> Option<(Self, isize)> {
        let len = *self.shape.as_slice().get(axis)?;
        if index >= len {
            return None;
        }
        let stride = *self.strides.as_slice().get(axis)?;
        let translation = checked_signed_mul(index, stride)?;

        let new_extent = match self.extent {
            None => None,
            Some(extent) => Some(extent.without_axis(AffineAxis::new(len, stride))?),
        };

        let mut shape = self.shape;
        let mut strides = self.strides;
        shape.try_remove(axis)?;
        strides.try_remove(axis)?;

        Some((
            Self {
                shape,
                strides,
                extent: new_extent,
            },
            translation,
        ))
    }

    pub fn row_major<S: Into<ShapeDyn>>(shape: S) -> Option<Self> {
        Self::contiguous(shape, Order::RowMajor)
    }

    pub fn col_major<S: Into<ShapeDyn>>(shape: S) -> Option<Self> {
        Self::contiguous(shape, Order::ColMajor)
    }

    pub fn contiguous<S: Into<ShapeDyn>>(shape: S, order: Order) -> Option<Self> {
        let shape = shape.into();
        let mut strides = vec![0_isize; shape.ndim()];
        fill_contiguous_strides(shape.as_slice(), &mut strides, order)?;
        let extent = if shape.as_slice().contains(&0) {
            None
        } else {
            Some(contiguous_extent(shape.as_slice(), &strides, order)?)
        };
        Some(Self {
            shape,
            strides: StridesDyn::from(strides),
            extent,
        })
    }
}

fn contiguous_extent(shape: &[usize], strides: &[isize], order: Order) -> Option<Extent> {
    let outer = match order {
        Order::RowMajor => shape.first().zip(strides.first()),
        Order::ColMajor => shape.last().zip(strides.last()),
    };
    let Some((&outer_len, &outer_stride)) = outer else {
        return Some(Extent::ORIGIN);
    };
    let outer_span = isize::try_from(outer_len - 1)
        .ok()?
        .checked_mul(outer_stride)?;
    let max_offset = outer_span.checked_add(outer_stride - 1)?;
    Some(Extent {
        min: 0,
        max: max_offset,
    })
}

fn axes_extent<Sh, St>(shape: &Sh, strides: &St) -> Option<Extent>
where
    Sh: Shape + ?Sized,
    St: Strides + ?Sized,
{
    Extent::of_axes(
        shape
            .iter_lens()
            .zip(strides.iter_strides())
            .map(|(len, stride)| AffineAxis::new(len, stride)),
    )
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
    Sh: IndexOwned,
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

unsafe impl<const N: usize> Layout for StridedLayoutN<N> {
    fn offset(&self, index: &Self::Index) -> Option<isize> {
        checked_offset_in_bounds(self.shape.as_slice(), self.strides.as_slice(), index)
    }

    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        unchecked_offset(self.strides.as_slice(), index)
    }

    fn extent(&self) -> Option<Extent> {
        self.extent
    }

    fn is_unique(&self) -> bool {
        conservative_uniqueness_fixed(&self.shape, self.strides.as_array())
    }
}

#[cfg(feature = "alloc")]
unsafe impl Layout for StridedLayoutDyn {
    fn offset(&self, index: &Self::Index) -> Option<isize> {
        checked_offset_in_bounds(self.shape.as_slice(), self.strides.as_slice(), index)
    }

    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        unchecked_offset(self.strides.as_slice(), index)
    }

    fn extent(&self) -> Option<Extent> {
        self.extent
    }

    fn is_unique(&self) -> bool {
        conservative_uniqueness_dyn(self.shape.as_slice(), self.strides.as_slice())
    }
}

impl<Sh, St> Strided for StridedLayout<Sh, St>
where
    Self: Layout<Shape = Sh, NDim = Sh::NDim>,
    Sh: IndexSpace + Shape,
    St: Strides<NDim = Sh::NDim>,
{
    type Strides = St;

    fn strides(&self) -> &Self::Strides {
        &self.strides
    }
}

fn compute_invert(
    extent: Option<Extent>,
    len: usize,
    stride: isize,
) -> Option<(isize, Option<Extent>, isize)> {
    if len <= 1 || extent.is_none() {
        return Some((stride, extent, 0));
    }
    let steps = len.checked_sub(1)?;
    let steps = isize::try_from(steps).ok()?;
    let translation = steps.checked_mul(stride)?;
    let inverted_stride = stride.checked_neg()?;
    let next_extent = extent?.shifted(translation.checked_neg()?)?;
    Some((inverted_stride, Some(next_extent), translation))
}

fn compute_slice_range(
    extent: Option<Extent>,
    axis_len: usize,
    stride: isize,
    start: usize,
    end: usize,
) -> Option<(usize, Option<Extent>, isize)> {
    if end > axis_len || start > end {
        return None;
    }
    let new_len = end - start;
    if new_len == 0 || extent.is_none() {
        return Some((new_len, None, 0));
    }
    let translation = isize::try_from(start).ok()?.checked_mul(stride)?;
    let next_extent = extent?
        .without_axis(AffineAxis::new(axis_len, stride))?
        .with_axis(AffineAxis::new(new_len, stride))?;
    Some((new_len, Some(next_extent), translation))
}

fn compute_step(
    extent: Option<Extent>,
    axis_len: usize,
    old_stride: isize,
    step: isize,
) -> Option<(usize, isize, Option<Extent>, isize)> {
    if step == 0 {
        return None;
    }
    let abs_step = step.unsigned_abs();
    let new_len = if axis_len == 0 {
        0
    } else if abs_step == 1 {
        axis_len
    } else {
        axis_len.div_ceil(abs_step)
    };

    if new_len == 0 || extent.is_none() {
        return Some((new_len, old_stride, None, 0));
    }

    let first = if step > 0 { 0 } else { axis_len - 1 };
    let translation = isize::try_from(first).ok()?.checked_mul(old_stride)?;
    let new_stride = if new_len <= 1 {
        old_stride
    } else {
        old_stride.checked_mul(step)?
    };
    let next_extent = extent?
        .without_axis(AffineAxis::new(axis_len, old_stride))?
        .with_axis(AffineAxis::new(new_len, new_stride))?;
    Some((new_len, new_stride, Some(next_extent), translation))
}

fn compute_split_at(
    extent: Option<Extent>,
    axis_len: usize,
    stride: isize,
    index: usize,
) -> Option<(Option<Extent>, Option<Extent>, isize)> {
    if index > axis_len {
        return None;
    }
    let left_len = index;
    let right_len = axis_len - index;
    let Some(extent) = extent else {
        return Some((None, None, 0));
    };
    let base = extent.without_axis(AffineAxis::new(axis_len, stride))?;
    let left_extent = if left_len == 0 {
        None
    } else {
        Some(base.with_axis(AffineAxis::new(left_len, stride))?)
    };
    let (right_extent, right_translation) = if right_len == 0 {
        (None, 0)
    } else {
        let translation = isize::try_from(index).ok()?.checked_mul(stride)?;
        let right = base.with_axis(AffineAxis::new(right_len, stride))?;
        (Some(right), translation)
    };
    Some((left_extent, right_extent, right_translation))
}

impl<const N: usize> StridedLayoutN<N> {
    fn slice_axis_bounds(self, axis: usize, range: AxisRange) -> Option<(Self, isize)> {
        let axis_len = self.shape.axis_len(axis)?;
        let Range { start, end } = range.resolve(axis_len)?;
        let stride = self.strides.axis_stride(axis)?;
        let (new_len, extent, translation) =
            compute_slice_range(self.extent, axis_len, stride, start, end)?;
        let shape = self.shape.with_value(axis, new_len)?;
        Some((
            Self {
                shape,
                strides: self.strides,
                extent,
            },
            translation,
        ))
    }
}

#[cfg(feature = "alloc")]
impl StridedLayoutDyn {
    fn slice_axis_bounds(mut self, axis: usize, range: AxisRange) -> Option<(Self, isize)> {
        let axis_len = self.shape.axis_len(axis)?;
        let Range { start, end } = range.resolve(axis_len)?;
        let stride = self.strides.axis_stride(axis)?;
        let (new_len, extent, translation) =
            compute_slice_range(self.extent, axis_len, stride, start, end)?;
        *self.shape.get_mut(axis)? = new_len;
        self.extent = extent;
        Some((self, translation))
    }
}

impl<const N: usize> ReorderAxes for StridedLayoutN<N> {
    type Reordered = Self;

    fn reverse_axes<P: Translate>(this: InBounds<P, Self>) -> Option<InBounds<P, Self::Reordered>> {
        this.try_map(|layout| {
            Some((
                Self {
                    shape: layout.shape.reverse_axes(),
                    strides: layout.strides.reverse_axes(),
                    extent: layout.extent,
                },
                0,
            ))
        })
    }

    fn swap_axes<P: Translate>(
        this: InBounds<P, Self>,
        first: usize,
        second: usize,
    ) -> Option<InBounds<P, Self::Reordered>> {
        this.try_map(|layout| {
            let shape = layout.shape.swap_axes(first, second)?;
            let strides = layout.strides.swap_axes(first, second)?;
            Some((
                Self {
                    shape,
                    strides,
                    extent: layout.extent,
                },
                0,
            ))
        })
    }

    fn permute_axes<P: Translate>(
        this: InBounds<P, Self>,
        order: &[usize],
    ) -> Option<InBounds<P, Self::Reordered>> {
        this.try_map(|layout| {
            let shape = layout.shape.permute_axes(order)?;
            let strides = layout.strides.permute_axes(order)?;
            Some((
                Self {
                    shape,
                    strides,
                    extent: layout.extent,
                },
                0,
            ))
        })
    }
}

#[cfg(feature = "alloc")]
impl ReorderAxes for StridedLayoutDyn {
    type Reordered = Self;

    fn reverse_axes<P: Translate>(this: InBounds<P, Self>) -> Option<InBounds<P, Self::Reordered>> {
        this.try_map(|layout| {
            Some((
                Self {
                    shape: layout.shape.reverse_axes(),
                    strides: layout.strides.reverse_axes(),
                    extent: layout.extent,
                },
                0,
            ))
        })
    }

    fn swap_axes<P: Translate>(
        this: InBounds<P, Self>,
        first: usize,
        second: usize,
    ) -> Option<InBounds<P, Self::Reordered>> {
        this.try_map(|layout| {
            let shape = layout.shape.swap_axes(first, second)?;
            let strides = layout.strides.swap_axes(first, second)?;
            Some((
                Self {
                    shape,
                    strides,
                    extent: layout.extent,
                },
                0,
            ))
        })
    }

    fn permute_axes<P: Translate>(
        this: InBounds<P, Self>,
        order: &[usize],
    ) -> Option<InBounds<P, Self::Reordered>> {
        this.try_map(|layout| {
            let shape = layout.shape.permute_axes(order)?;
            let strides = layout.strides.permute_axes(order)?;
            Some((
                Self {
                    shape,
                    strides,
                    extent: layout.extent,
                },
                0,
            ))
        })
    }
}

impl<const N: usize> InvertAxis for StridedLayoutN<N> {
    type Inverted = Self;

    fn invert_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
    ) -> Option<InBounds<P, Self::Inverted>> {
        this.try_map(|layout| {
            let len = layout.shape.axis_len(axis)?;
            let stride = layout.strides.axis_stride(axis)?;
            let (next_stride, extent, translation) = compute_invert(layout.extent, len, stride)?;
            let strides = layout.strides.with_value(axis, next_stride)?;
            Some((
                Self {
                    shape: layout.shape,
                    strides,
                    extent,
                },
                translation,
            ))
        })
    }
}

#[cfg(feature = "alloc")]
impl InvertAxis for StridedLayoutDyn {
    type Inverted = Self;

    fn invert_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
    ) -> Option<InBounds<P, Self::Inverted>> {
        this.try_map(|layout| {
            let len = layout.shape.axis_len(axis)?;
            let stride = layout.strides.axis_stride(axis)?;
            let (next_stride, extent, translation) = compute_invert(layout.extent, len, stride)?;
            let strides = layout.strides.with_value(axis, next_stride)?;
            Some((
                Self {
                    shape: layout.shape,
                    strides,
                    extent,
                },
                translation,
            ))
        })
    }
}

impl<const N: usize> StepAxis for StridedLayoutN<N> {
    type Stepped = Self;

    #[inline]
    fn step_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        step: isize,
    ) -> Option<InBounds<P, Self::Stepped>> {
        this.try_map(|layout| {
            let axis_len = layout.shape.axis_len(axis)?;
            let old_stride = layout.strides.axis_stride(axis)?;
            let (new_len, new_stride, extent, translation) =
                compute_step(layout.extent, axis_len, old_stride, step)?;
            let shape = layout.shape.with_value(axis, new_len)?;
            let strides = layout.strides.with_value(axis, new_stride)?;
            Some((
                Self {
                    shape,
                    strides,
                    extent,
                },
                translation,
            ))
        })
    }
}

#[cfg(feature = "alloc")]
impl StepAxis for StridedLayoutDyn {
    type Stepped = Self;

    fn step_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        step: isize,
    ) -> Option<InBounds<P, Self::Stepped>> {
        this.try_map(|mut layout| {
            let axis_len = layout.shape.axis_len(axis)?;
            let old_stride = layout.strides.axis_stride(axis)?;
            let (new_len, new_stride, extent, translation) =
                compute_step(layout.extent, axis_len, old_stride, step)?;
            *layout.shape.get_mut(axis)? = new_len;
            *layout.strides.as_mut_slice().get_mut(axis)? = new_stride;
            layout.extent = extent;
            Some((layout, translation))
        })
    }
}

impl<const N: usize> SplitAt for StridedLayoutN<N> {
    type Part = Self;

    fn split_at<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        index: usize,
    ) -> Option<InBoundsPair<P, Self::Part, Self::Part>> {
        this.try_split(|layout| {
            let axis_len = layout.shape.axis_len(axis)?;
            let stride = layout.strides.axis_stride(axis)?;
            let (left_extent, right_extent, right_translation) =
                compute_split_at(layout.extent, axis_len, stride, index)?;
            let left_shape = layout.shape.with_value(axis, index)?;
            let right_shape = layout.shape.with_value(axis, axis_len - index)?;
            Some(SplitLayouts::new(
                Self {
                    shape: left_shape,
                    strides: layout.strides,
                    extent: left_extent,
                },
                Self {
                    shape: right_shape,
                    strides: layout.strides,
                    extent: right_extent,
                },
                right_translation,
            ))
        })
    }
}

#[cfg(feature = "alloc")]
impl SplitAt for StridedLayoutDyn {
    type Part = Self;

    fn split_at<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        index: usize,
    ) -> Option<InBoundsPair<P, Self::Part, Self::Part>> {
        this.try_split(|layout| {
            let axis_len = layout.shape.axis_len(axis)?;
            let stride = layout.strides.axis_stride(axis)?;
            let (left_extent, right_extent, right_translation) =
                compute_split_at(layout.extent, axis_len, stride, index)?;
            let mut left_shape = layout.shape.clone();
            *left_shape.get_mut(axis)? = index;
            let mut right_shape = layout.shape;
            *right_shape.get_mut(axis)? = axis_len - index;
            Some(SplitLayouts::new(
                Self {
                    shape: left_shape,
                    strides: layout.strides.clone(),
                    extent: left_extent,
                },
                Self {
                    shape: right_shape,
                    strides: layout.strides,
                    extent: right_extent,
                },
                right_translation,
            ))
        })
    }
}

impl<const N: usize> SliceAxis for StridedLayoutN<N> {
    type Sliced = Self;

    fn slice_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        range: AxisRange,
    ) -> Option<InBounds<P, Self::Sliced>> {
        this.try_map(|layout| layout.slice_axis_bounds(axis, range))
    }
}

#[cfg(feature = "alloc")]
impl SliceAxis for StridedLayoutDyn {
    type Sliced = Self;

    fn slice_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        range: AxisRange,
    ) -> Option<InBounds<P, Self::Sliced>> {
        this.try_map(|layout| layout.slice_axis_bounds(axis, range))
    }
}

impl<const N: usize> SplitAxis for StridedLayoutN<N> {
    type Origins = Self;
    type Body = Self;

    fn split_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
    ) -> Option<InBoundsPair<P, Self::Origins, Self::Body>> {
        let origins = this.try_derive(|layout| {
            let mut shape = layout.shape.into_array();
            *shape.get_mut(axis)? = 1;
            Some((Self::try_new(ShapeN::new(shape), layout.strides)?, 0))
        })?;
        let body = this.try_derive(|layout| {
            let mut shape = [1; N];
            *shape.get_mut(axis)? = layout.shape.axis_len(axis)?;
            Some((Self::try_new(ShapeN::new(shape), layout.strides)?, 0))
        })?;
        Some((origins, body))
    }
}

fn checked_signed_mul(len: usize, stride: isize) -> Option<isize> {
    if len == 0 || stride == 0 {
        return Some(0);
    }
    isize::try_from(len).ok()?.checked_mul(stride)
}

fn compute_merge_axis(
    len_take: usize,
    stride_take: isize,
    len_into: usize,
    stride_into: isize,
) -> Option<(usize, isize)> {
    if len_take == 0 || len_into == 0 {
        return Some((0, 0));
    }
    if len_take == 1 {
        return Some((len_into, stride_into));
    }
    if len_into == 1 {
        return Some((len_take, stride_take));
    }
    if checked_signed_mul(len_into, stride_into)? != stride_take {
        return None;
    }
    let new_len = len_take.checked_mul(len_into)?;
    Some((new_len, stride_into))
}

fn compute_reshape_strides(
    src_shape: &[usize],
    src_strides: &[isize],
    dst_shape: &[usize],
    dst_strides: &mut [isize],
) -> Option<()> {
    let mut src_iter = src_shape.iter().zip(src_strides.iter());
    let mut cur_len = 1_usize;
    let mut cur_stride = 0_isize;
    let mut pending: Option<(usize, isize)> = None;

    for (&t_len, out_stride) in dst_shape.iter().zip(dst_strides.iter_mut()) {
        if t_len == 1 {
            *out_stride = 0;
            continue;
        }
        while cur_len == 1 {
            let (mut b_len, mut b_stride) = if let Some(next) = pending.take() {
                next
            } else {
                let (&len, &stride) = src_iter.find(|&(&l, _)| l != 1)?;
                (len, stride)
            };
            for (&len, &stride) in src_iter.by_ref() {
                if len == 1 {
                    continue;
                }
                if checked_signed_mul(len, stride) == Some(b_stride) {
                    b_len *= len;
                    b_stride = stride;
                } else {
                    pending = Some((len, stride));
                    break;
                }
            }
            cur_len = b_len;
            cur_stride = b_stride;
        }
        if !cur_len.is_multiple_of(t_len) {
            return None;
        }
        cur_len /= t_len;
        *out_stride = checked_signed_mul(cur_len, cur_stride)?;
    }

    Some(())
}

impl<const N: usize> StridedLayoutN<N> {
    #[cfg(feature = "alloc")]
    pub fn into_dyn(self) -> StridedLayoutDyn {
        StridedLayout {
            shape: ShapeDyn::new(self.shape.as_array()),
            strides: StridesDyn::new(self.strides.as_array()),
            extent: self.extent,
        }
    }

    fn index_axis_into<const M: usize>(
        self,
        axis: usize,
        index: usize,
    ) -> Option<(StridedLayoutN<M>, isize)> {
        let len = *self.shape.as_array().get(axis)?;
        if index >= len {
            return None;
        }
        let stride = *self.strides.as_array().get(axis)?;
        let translation = checked_signed_mul(index, stride)?;

        let new_extent = match self.extent {
            None => None,
            Some(extent) => Some(extent.without_axis(AffineAxis::new(len, stride))?),
        };

        let mut shape = [0; M];
        let mut strides = [0; M];
        let src_shape = self.shape.as_array();
        let src_strides = self.strides.as_array();
        shape
            .get_mut(..axis)?
            .copy_from_slice(src_shape.get(..axis)?);
        strides
            .get_mut(..axis)?
            .copy_from_slice(src_strides.get(..axis)?);
        shape
            .get_mut(axis..)?
            .copy_from_slice(src_shape.get(axis + 1..)?);
        strides
            .get_mut(axis..)?
            .copy_from_slice(src_strides.get(axis + 1..)?);

        Some((
            StridedLayout {
                shape: ShapeN::new(shape),
                strides: StridesN::new(strides),
                extent: new_extent,
            },
            translation,
        ))
    }

    fn insert_axis_into<const M: usize>(self, axis: usize) -> Option<StridedLayoutN<M>> {
        if axis > N {
            return None;
        }

        let mut shape = [1; M];
        let mut strides = [0; M];
        for (src_idx, (&src_len, &src_stride)) in self
            .shape
            .as_array()
            .iter()
            .zip(self.strides.as_array().iter())
            .enumerate()
        {
            let dst_idx = if src_idx < axis { src_idx } else { src_idx + 1 };
            *shape.get_mut(dst_idx)? = src_len;
            *strides.get_mut(dst_idx)? = src_stride;
        }

        Some(StridedLayout {
            shape: ShapeN::new(shape),
            strides: StridesN::new(strides),
            extent: self.extent,
        })
    }

    fn merge_axes_into<const M: usize>(
        self,
        take: usize,
        into: usize,
    ) -> Option<StridedLayoutN<M>> {
        if take >= N || into >= N || take == into {
            return None;
        }

        let len_take = *self.shape.as_array().get(take)?;
        let stride_take = *self.strides.as_array().get(take)?;
        let len_into = *self.shape.as_array().get(into)?;
        let stride_into = *self.strides.as_array().get(into)?;
        let (merged_len, merged_stride) =
            compute_merge_axis(len_take, stride_take, len_into, stride_into)?;

        let mut shape = [0; M];
        let mut strides = [0; M];
        let mut dst_idx = 0;
        for (src_idx, (&src_len, &src_stride)) in self
            .shape
            .as_array()
            .iter()
            .zip(self.strides.as_array().iter())
            .enumerate()
        {
            if src_idx == take {
                continue;
            }
            let (out_len, out_stride) = if src_idx == into {
                (merged_len, merged_stride)
            } else {
                (src_len, src_stride)
            };
            *shape.get_mut(dst_idx)? = out_len;
            *strides.get_mut(dst_idx)? = out_stride;
            dst_idx += 1;
        }

        Some(StridedLayout {
            shape: ShapeN::new(shape),
            strides: StridesN::new(strides),
            extent: self.extent,
        })
    }
}

fn remove_axis_fixed<const N: usize, const M: usize>(
    shape: &[usize; N],
    strides: &[isize; N],
    axis: usize,
) -> Option<([usize; M], [isize; M])> {
    if axis >= N || M + 1 != N {
        return None;
    }
    let mut out_shape = [0_usize; M];
    let mut out_strides = [0_isize; M];
    let mut dst = 0_usize;
    for (src, (&dim, &stride)) in shape.iter().zip(strides.iter()).enumerate() {
        if src != axis {
            if let Some(slot) = out_shape.get_mut(dst) {
                *slot = dim;
            }
            if let Some(slot) = out_strides.get_mut(dst) {
                *slot = stride;
            }
            dst += 1;
        }
    }
    Some((out_shape, out_strides))
}

macro_rules! impl_rank_step {
    ($(($higher:literal, $lower:literal)),* $(,)?) => {
        $(
            impl Lanes for StridedLayoutN<$higher> {
                type Outer = StridedLayoutN<$lower>;
                type Lane = LaneLayout;

                fn lanes_plan<P: Translate>(this: &InBounds<P, Self>, axis: usize) -> Option<InBoundsTiles<P, Self::Outer, Self::Lane>> { this.try_derive(|layout| {
                    let len = layout.shape.axis_len(axis)?;
                    let stride = layout.strides.axis_stride(axis)?;
                    let lane = LaneLayout::try_new(len, stride)?;
                    let (outer_shape, outer_strides) =
                        remove_axis_fixed::<$higher, $lower>(
                            layout.shape.as_array(),
                            layout.strides.as_array(),
                            axis,
                        )?;
                    let outer = StridedLayoutN::<$lower>::try_new(
                        ShapeN::new(outer_shape),
                        StridesN::new(outer_strides),
                    )?;
                    Some((TilePlan::new(outer, lane), 0))
                }) }
            }

            impl IndexAxis for StridedLayoutN<$higher> {
                type Indexed = StridedLayoutN<$lower>;

                fn index_axis<P: Translate>(this: InBounds<P, Self>, axis: usize, index: usize) -> Option<InBounds<P, Self::Indexed>> { this.try_map(|layout| {
                    layout.index_axis_into(axis, index)
                }) }

                #[inline]
                fn axis_plan<P: Translate>(this: &InBounds<P, Self>, axis: usize) -> Option<InBoundsTiles<P, LaneLayout, Self::Indexed>> {
this.try_derive(|layout| {
let lane = LaneLayout::try_new(layout.shape.axis_len(axis)?, layout.strides.axis_stride(axis)?)?;
let (sub, _) = layout.index_axis_into(axis, 0)?;
Some((TilePlan::new(lane, sub), 0))
})
}
            }

            impl InsertAxis for StridedLayoutN<$lower> {
                type Inserted = StridedLayoutN<$higher>;

                fn insert_axis<P: Translate>(this: InBounds<P, Self>, axis: usize) -> Option<InBounds<P, Self::Inserted>> { this.try_map(|layout| {
                    Some((layout.insert_axis_into(axis)?, 0))
                }) }
            }

            impl MergeAxes for StridedLayoutN<$higher> {
                type Merged = StridedLayoutN<$lower>;

                fn merge_axes<P: Translate>(this: InBounds<P, Self>, take: usize, into: usize) -> Option<InBounds<P, Self::Merged>> { this.try_map(|layout| {
                    Some((layout.merge_axes_into(take, into)?, 0))
                }) }
            }
        )*
    };
}

impl_rank_step!(
    (1, 0),
    (2, 1),
    (3, 2),
    (4, 3),
    (5, 4),
    (6, 5),
    (7, 6),
    (8, 7),
    (9, 8),
    (10, 9),
    (11, 10),
    (12, 11),
);

#[cfg(feature = "alloc")]
impl StridedLayoutDyn {
    pub fn try_into_fixed<const N: usize>(self) -> Option<StridedLayoutN<N>> {
        let shape: [usize; N] = self.shape.as_slice().try_into().ok()?;
        let strides: [isize; N] = self.strides.as_slice().try_into().ok()?;
        Some(StridedLayout {
            shape: ShapeN::new(shape),
            strides: StridesN::new(strides),
            extent: self.extent,
        })
    }
}

#[cfg(feature = "alloc")]
impl Lanes for StridedLayoutDyn {
    type Outer = Self;
    type Lane = LaneLayout;

    fn lanes_plan<P: Translate>(
        this: &InBounds<P, Self>,
        axis: usize,
    ) -> Option<InBoundsTiles<P, Self::Outer, Self::Lane>> {
        this.try_derive(|layout| {
            let len = layout.shape.axis_len(axis)?;
            let stride = layout.strides.axis_stride(axis)?;
            let lane = LaneLayout::try_new(len, stride)?;
            let mut shape = Vec::from(layout.shape.as_slice());
            let mut strides = Vec::from(layout.strides.as_slice());
            shape.remove(axis);
            strides.remove(axis);
            let outer = Self::try_new(ShapeDyn::from(shape), StridesDyn::from(strides))?;
            Some((TilePlan::new(outer, lane), 0))
        })
    }
}

#[cfg(feature = "alloc")]
impl IndexAxis for StridedLayoutDyn {
    type Indexed = Self;

    fn index_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        index: usize,
    ) -> Option<InBounds<P, Self::Indexed>> {
        this.try_map(|layout| layout.index_axis_into(axis, index))
    }

    #[inline]
    fn axis_plan<P: Translate>(
        this: &InBounds<P, Self>,
        axis: usize,
    ) -> Option<InBoundsTiles<P, LaneLayout, Self::Indexed>> {
        this.try_derive(|layout| {
            let lane = LaneLayout::try_new(
                layout.shape.axis_len(axis)?,
                layout.strides.axis_stride(axis)?,
            )?;
            let (sub, _) = layout.clone().index_axis_into(axis, 0)?;
            Some((TilePlan::new(lane, sub), 0))
        })
    }
}

#[cfg(feature = "alloc")]
impl InsertAxis for StridedLayoutDyn {
    type Inserted = Self;

    fn insert_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
    ) -> Option<InBounds<P, Self::Inserted>> {
        this.try_map(|mut layout| {
            layout.shape.try_insert(axis, 1)?;
            layout.strides.try_insert(axis, 0)?;

            Some((layout, 0))
        })
    }
}

#[cfg(feature = "alloc")]
impl MergeAxes for StridedLayoutDyn {
    type Merged = Self;

    fn merge_axes<P: Translate>(
        this: InBounds<P, Self>,
        take: usize,
        into: usize,
    ) -> Option<InBounds<P, Self::Merged>> {
        this.try_map(|mut layout| {
            let ndim = layout.ndim();
            if take >= ndim || into >= ndim || take == into {
                return None;
            }

            let len_take = *layout.shape.as_slice().get(take)?;
            let stride_take = *layout.strides.as_slice().get(take)?;
            let len_into = *layout.shape.as_slice().get(into)?;
            let stride_into = *layout.strides.as_slice().get(into)?;
            let (merged_len, merged_stride) =
                compute_merge_axis(len_take, stride_take, len_into, stride_into)?;

            *layout.shape.as_mut_slice().get_mut(into)? = merged_len;
            *layout.strides.as_mut_slice().get_mut(into)? = merged_stride;
            layout.shape.try_remove(take)?;
            layout.strides.try_remove(take)?;

            Some((layout, 0))
        })
    }
}

impl<const N: usize> Reshape for StridedLayoutN<N> {
    type Reshaped<const M: usize> = StridedLayoutN<M>;

    fn reshape<P: Translate, const M: usize>(
        this: InBounds<P, Self>,
        target: ShapeN<M>,
    ) -> Option<InBounds<P, Self::Reshaped<M>>> {
        this.try_map(|layout| {
            let src_size = layout.shape.size()?;
            let dst_size = target.size()?;
            if src_size != dst_size {
                return None;
            }
            let mut strides = [0; M];
            if src_size == 0 {
                return Some((
                    StridedLayout {
                        shape: target,
                        strides: StridesN::new(strides),
                        extent: None,
                    },
                    0,
                ));
            }
            compute_reshape_strides(
                layout.shape.as_array(),
                layout.strides.as_array(),
                target.as_array(),
                &mut strides,
            )?;
            Some((
                StridedLayout {
                    shape: target,
                    strides: StridesN::new(strides),
                    extent: layout.extent,
                },
                0,
            ))
        })
    }
}

#[cfg(feature = "alloc")]
impl<const N: usize> ReshapeDyn for StridedLayoutN<N> {
    type Reshaped = StridedLayoutDyn;

    fn reshape_dyn<P: Translate>(
        this: InBounds<P, Self>,
        target: ShapeDyn,
    ) -> Option<InBounds<P, Self::Reshaped>> {
        this.try_map(|layout| {
            let src_size = layout.shape.size()?;
            let dst_size = target.size()?;
            if src_size != dst_size {
                return None;
            }
            let mut strides = vec![0; target.ndim()];
            if src_size == 0 {
                return Some((
                    StridedLayout {
                        shape: target,
                        strides: StridesDyn::from(strides),
                        extent: None,
                    },
                    0,
                ));
            }
            compute_reshape_strides(
                layout.shape.as_array(),
                layout.strides.as_array(),
                target.as_slice(),
                &mut strides,
            )?;
            Some((
                StridedLayout {
                    shape: target,
                    strides: StridesDyn::from(strides),
                    extent: layout.extent,
                },
                0,
            ))
        })
    }
}

#[cfg(feature = "alloc")]
impl Reshape for StridedLayoutDyn {
    type Reshaped<const M: usize> = StridedLayoutN<M>;

    fn reshape<P: Translate, const M: usize>(
        this: InBounds<P, Self>,
        target: ShapeN<M>,
    ) -> Option<InBounds<P, Self::Reshaped<M>>> {
        this.try_map(|layout| {
            let src_size = layout.shape.size()?;
            let dst_size = target.size()?;
            if src_size != dst_size {
                return None;
            }
            let mut strides = [0; M];
            if src_size == 0 {
                return Some((
                    StridedLayout {
                        shape: target,
                        strides: StridesN::new(strides),
                        extent: None,
                    },
                    0,
                ));
            }
            compute_reshape_strides(
                layout.shape.as_slice(),
                layout.strides.as_slice(),
                target.as_array(),
                &mut strides,
            )?;
            Some((
                StridedLayout {
                    shape: target,
                    strides: StridesN::new(strides),
                    extent: layout.extent,
                },
                0,
            ))
        })
    }
}

#[cfg(feature = "alloc")]
impl ReshapeDyn for StridedLayoutDyn {
    type Reshaped = Self;

    fn reshape_dyn<P: Translate>(
        this: InBounds<P, Self>,
        target: ShapeDyn,
    ) -> Option<InBounds<P, Self::Reshaped>> {
        this.try_map(|layout| {
            let src_size = layout.shape.size()?;
            let dst_size = target.size()?;
            if src_size != dst_size {
                return None;
            }
            let mut strides = vec![0; target.ndim()];
            if src_size == 0 {
                return Some((
                    Self {
                        shape: target,
                        strides: StridesDyn::from(strides),
                        extent: None,
                    },
                    0,
                ));
            }
            compute_reshape_strides(
                layout.shape.as_slice(),
                layout.strides.as_slice(),
                target.as_slice(),
                &mut strides,
            )?;
            Some((
                Self {
                    shape: target,
                    strides: StridesDyn::from(strides),
                    extent: layout.extent,
                },
                0,
            ))
        })
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;
    use nd_layout::{
        AxisChunks, ExactChunks, IndexSpace, Layout, Offsets, Run, Windows, fold_runs,
    };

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
                if let Some(Extent { min, max }) = layout.extent() {
                    assert!(min <= checked && checked <= max);
                }
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn exact_chunks_stay_within_bounds_and_preserve_uniqueness() {
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        let c0: usize = kani::any();
        let c1: usize = kani::any();
        kani::assume((1..=3).contains(&d0) && (1..=3).contains(&d1));
        kani::assume((-3..=3).contains(&s0) && (-3..=3).contains(&s1));
        kani::assume((1..=3).contains(&c0) && (1..=3).contains(&c1));

        let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
        else {
            return;
        };
        let Some(Extent {
            min: min_off,
            max: max_off,
        }) = layout.extent()
        else {
            return;
        };
        let Some(plan) = InBounds::unplaced(layout)
            .exact_chunks_plan(&ShapeN::new([c0, c1]))
            .map(InBounds::into_inner)
        else {
            return;
        };
        let outer = *plan.outer();
        let inner = *plan.inner();
        let n0 = d0 / c0;
        let n1 = d1 / c1;
        if n0 > 0 && n1 > 0 {
            if layout.is_unique() {
                assert!(inner.is_unique());
            }
            let b0: usize = kani::any();
            let b1: usize = kani::any();
            let i0: usize = kani::any();
            let i1: usize = kani::any();
            kani::assume(b0 < n0 && b1 < n1 && i0 < c0 && i1 < c1);
            let base = outer.offset(&[b0, b1]).expect("valid outer chunk index");
            let elem = base + inner.offset(&[i0, i1]).expect("valid inner index");
            assert!(elem >= min_off && elem <= max_off);
        }
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn lanes_plan_stays_within_bounds_and_preserves_uniqueness() {
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        let axis: usize = kani::any();
        kani::assume((1..=3).contains(&d0) && (1..=3).contains(&d1));
        kani::assume((-3..=3).contains(&s0) && (-3..=3).contains(&s1));
        kani::assume(axis < 2);

        let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
        else {
            return;
        };
        let Some(Extent {
            min: min_off,
            max: max_off,
        }) = layout.extent()
        else {
            return;
        };
        let Some(plan) = InBounds::unplaced(layout)
            .lanes_plan(axis)
            .map(InBounds::into_inner)
        else {
            return;
        };
        let outer = *plan.outer();
        let lane = *plan.inner();
        if layout.is_unique() {
            assert!(outer.is_unique());
            assert!(lane.is_unique());
        }
        let outer_len = outer.shape().as_array()[0];
        let o: usize = kani::any();
        let i: usize = kani::any();
        kani::assume(o < outer_len && i < lane.len());
        let base = outer.offset(&[o]).expect("valid outer lane index");
        let elem = base + lane.offset(&[i]).expect("valid lane index");
        assert!(elem >= min_off && elem <= max_off);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn windows_stay_within_bounds_and_preserve_uniqueness() {
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        let w0: usize = kani::any();
        let w1: usize = kani::any();
        kani::assume((1..=3).contains(&d0) && (1..=3).contains(&d1));
        kani::assume((-3..=3).contains(&s0) && (-3..=3).contains(&s1));
        kani::assume((1..=3).contains(&w0) && (1..=3).contains(&w1));

        let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
        else {
            return;
        };
        let Some(Extent {
            min: min_off,
            max: max_off,
        }) = layout.extent()
        else {
            return;
        };
        let Some(plan) = InBounds::unplaced(layout)
            .windows_plan(&ShapeN::new([w0, w1]))
            .map(InBounds::into_inner)
        else {
            return;
        };
        let outer = *plan.outer();
        let inner = *plan.inner();
        if d0 >= w0 && d1 >= w1 {
            if layout.is_unique() {
                assert!(inner.is_unique());
            }
            let b0: usize = kani::any();
            let b1: usize = kani::any();
            let i0: usize = kani::any();
            let i1: usize = kani::any();
            kani::assume(b0 <= d0 - w0 && b1 <= d1 - w1 && i0 < w0 && i1 < w1);
            let base = outer.offset(&[b0, b1]).expect("valid outer window index");
            let elem = base + inner.offset(&[i0, i1]).expect("valid window index");
            assert!(elem >= min_off && elem <= max_off);
        }
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn axis_chunks_stay_within_bounds_and_disjoint() {
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        let chunk: usize = kani::any();
        kani::assume((1..=3).contains(&d0) && (1..=3).contains(&d1));
        kani::assume((-3..=3).contains(&s0) && (-3..=3).contains(&s1));
        kani::assume((1..=3).contains(&chunk));

        let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
        else {
            return;
        };
        let Some(Extent {
            min: min_off,
            max: max_off,
        }) = layout.extent()
        else {
            return;
        };
        let Some(plan) = InBounds::unplaced(layout)
            .axis_chunks_plan(0, chunk)
            .map(InBounds::into_inner)
        else {
            return;
        };
        let count = plan.len();
        assert!(count > 0);
        let idx: usize = kani::any();
        kani::assume(idx < count);
        let (sub, base) = plan.chunk_at(idx).expect("valid chunk index");
        if layout.is_unique() {
            assert!(sub.is_unique());
        }
        let i0: usize = kani::any();
        let i1: usize = kani::any();
        kani::assume(sub.contains(&[i0, i1]));
        let elem = base + sub.offset(&[i0, i1]).expect("valid sub index");
        assert!(elem >= min_off && elem <= max_off);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn fold_ordered_runs_matches_offsets_2d() {
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        kani::assume(d0 <= 2 && d1 <= 2);
        kani::assume((-2..=2).contains(&s0) && (-2..=2).contains(&s1));

        let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
        else {
            return;
        };
        let bounds = layout.extent();
        let mut expected = Offsets::new(&layout, Order::RowMajor);
        let count = fold_runs(
            &layout,
            Some(Order::RowMajor),
            0_usize,
            |mut visited,
             Run {
                 offset: start,
                 len,
                 stride,
             }| {
                let mut off = start;
                let mut i = 0;
                while i < len {
                    assert_eq!(expected.next(), Some(off));
                    if let Some(Extent {
                        min: min_off,
                        max: max_off,
                    }) = bounds
                    {
                        assert!(off >= min_off && off <= max_off);
                    }
                    visited += 1;
                    i += 1;
                    if i < len {
                        off += stride;
                    }
                }
                visited
            },
        );
        assert_eq!(expected.next(), None);
        assert_eq!(count, d0 * d1);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn fold_unordered_runs_covers_offsets_2d() {
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        kani::assume(d0 <= 2 && d1 <= 2);
        kani::assume((-2..=2).contains(&s0) && (-2..=2).contains(&s1));

        let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
        else {
            return;
        };
        let bounds = layout.extent();
        let expected_sum: isize = Offsets::new(&layout, Order::RowMajor).sum();
        let (count, sum) = fold_runs(
            &layout,
            None,
            (0_usize, 0_isize),
            |(mut visited, mut acc),
             Run {
                 offset: start,
                 len,
                 stride,
             }| {
                let mut off = start;
                let mut i = 0;
                while i < len {
                    if let Some(Extent {
                        min: min_off,
                        max: max_off,
                    }) = bounds
                    {
                        assert!(off >= min_off && off <= max_off);
                    }
                    visited += 1;
                    acc += off;
                    i += 1;
                    if i < len {
                        off += stride;
                    }
                }
                (visited, acc)
            },
        );
        assert_eq!(count, d0 * d1);
        assert_eq!(sum, expected_sum);
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn axis_plan_matches_index_axis_2d() {
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        let axis: usize = kani::any();
        kani::assume((1..=3).contains(&d0) && (1..=3).contains(&d1));
        kani::assume((-3..=3).contains(&s0) && (-3..=3).contains(&s1));
        kani::assume(axis < 2);

        let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
        else {
            return;
        };
        let Some(plan) = InBounds::unplaced(layout).axis_plan(axis) else {
            return;
        };
        let (outer, sub) = plan.into_inner().into_parts();
        let step = outer.stride();
        let idx: usize = kani::any();
        let axis_len = if axis == 0 { d0 } else { d1 };
        kani::assume(idx < axis_len);
        let (expected_off, indexed) = InBounds::unplaced(layout)
            .index_axis(axis, idx)
            .expect("valid axis index")
            .into_parts();
        assert_eq!(sub.shape().as_array()[0], indexed.shape().as_array()[0]);
        assert_eq!(sub.strides().as_array()[0], indexed.strides().as_array()[0]);
        assert_eq!(sub.extent(), indexed.extent());
        assert_eq!((idx as isize) * step, expected_off);
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn axis_windows_stay_within_bounds_and_preserve_uniqueness() {
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        let axis: usize = kani::any();
        let win: usize = kani::any();
        kani::assume((1..=3).contains(&d0) && (1..=3).contains(&d1));
        kani::assume((-3..=3).contains(&s0) && (-3..=3).contains(&s1));
        kani::assume(axis < 2 && win <= 4);

        let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
        else {
            return;
        };
        let Some(plan) = InBounds::unplaced(layout)
            .axis_windows_plan(axis, win)
            .map(InBounds::into_inner)
        else {
            return;
        };
        if plan.outer().len() == 0 {
            return;
        }
        let Extent {
            min: min_off,
            max: max_off,
        } = layout.extent().expect("non-empty bounds");
        let o: usize = kani::any();
        let i0: usize = kani::any();
        let i1: usize = kani::any();
        kani::assume(o < plan.outer().len());
        kani::assume(i0 < plan.inner().shape().as_array()[0]);
        kani::assume(i1 < plan.inner().shape().as_array()[1]);
        let base = plan.outer().offset(&[o]).expect("outer offset");
        let rel = plan.inner().offset(&[i0, i1]).expect("inner offset");
        let total = base.checked_add(rel).expect("no overflow");
        assert!(total >= min_off && total <= max_off);
        if layout.is_unique() {
            assert!(plan.inner().is_unique());
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn step_axis_stays_within_bounds_and_preserves_uniqueness() {
        let d0: usize = kani::any();
        let d1: usize = kani::any();
        let s0: isize = kani::any();
        let s1: isize = kani::any();
        let axis: usize = kani::any();
        let step: isize = kani::any();
        kani::assume((1..=3).contains(&d0) && (1..=3).contains(&d1));
        kani::assume((-3..=3).contains(&s0) && (-3..=3).contains(&s1));
        kani::assume(axis < 2 && (-3..=3).contains(&step));

        let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
        else {
            return;
        };
        let Some(stepped) = InBounds::unplaced(layout).step_axis(axis, step) else {
            return;
        };
        let (translation, stepped) = stepped.into_parts();
        let Extent {
            min: min_off,
            max: max_off,
        } = layout.extent().expect("non-empty bounds");
        let [sd0, sd1] = *stepped.shape().as_array();
        if sd0 == 0 || sd1 == 0 {
            return;
        }
        let i0: usize = kani::any();
        let i1: usize = kani::any();
        kani::assume(i0 < sd0 && i1 < sd1);
        let off = stepped.offset(&[i0, i1]).expect("stepped offset");
        let total = translation.checked_add(off).expect("no overflow");
        assert!(total >= min_off && total <= max_off);
        if layout.is_unique() {
            assert!(stepped.is_unique());
        }
    }
}
