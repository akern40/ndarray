use core::ops::{Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use nd_layout::ShapeDyn;
use nd_layout::{
    AffineAxis, AffinePlan, AffineTraversal, AxisChunkPlan, AxisChunks, AxisWindows, Broadcast,
    ExactChunks, IndexAxis, IndexSpace, InsertAxis, InvertAxis, LaneLayout, LanePlan, Lanes,
    Layout, MergeAxes, Order, Ranked, ReorderAxes, ReorderShape, Reshape, ResizeAxis, Shape,
    ShapeN, SliceAxis, SplitAt, SplitAxis, SplitLayouts, StepAxis, TilePlan, Windows,
};

#[cfg(feature = "alloc")]
use crate::StridesDyn;
use crate::strides::fill_contiguous_strides;
use crate::{Strides, StridesN};

pub trait Strided: Layout {
    type Strides: Strides<NDim = Self::NDim>;

    fn strides(&self) -> &Self::Strides;
}

#[inline]
fn fold_fixed_ordered_runs<const N: usize, B, F>(
    order: Order,
    dims: &[usize; N],
    strides: &[isize; N],
    contiguous_len: Option<usize>,
    mut init: B,
    mut f: F,
) -> B
where
    F: FnMut(B, isize, usize, isize) -> B,
{
    let mut ordered_dims = *dims;
    let mut ordered_strides = *strides;
    if order == Order::ColMajor {
        ordered_dims.reverse();
        ordered_strides.reverse();
    }
    let dims = &ordered_dims;
    let strides = &ordered_strides;
    let contiguous_len = if order == Order::ColMajor {
        forward_contiguous_len(&ShapeN::new(ordered_dims), &ordered_strides)
    } else {
        contiguous_len
    };
    let (inner_len, inner_stride, single_run) = if let Some(len) = contiguous_len {
        if len == 0 {
            return init;
        }
        (len, 1_isize, true)
    } else if N == 0 {
        (1_usize, 1_isize, true)
    } else {
        for &d in dims {
            if d == 0 {
                return init;
            }
        }
        let Some(&inner_len) = dims.last() else {
            return init;
        };
        let Some(&inner_stride) = strides.last() else {
            return init;
        };
        (inner_len, inner_stride, N == 1)
    };
    let mut coords = [0_usize; N];
    let mut offset = 0_isize;
    loop {
        init = f(init, offset, inner_len, inner_stride);
        if single_run {
            break;
        }
        let mut axis = N - 1;
        let mut advanced = false;
        while axis > 0 {
            axis -= 1;
            let (Some(coord), Some(&dim), Some(&stride)) =
                (coords.get_mut(axis), dims.get(axis), strides.get(axis))
            else {
                break;
            };
            *coord += 1;
            if *coord < dim {
                offset = offset.wrapping_add(stride);
                advanced = true;
                break;
            }
            *coord = 0;
            if let Ok(span) = isize::try_from(dim - 1) {
                offset = offset.wrapping_sub(span.wrapping_mul(stride));
            }
        }
        if !advanced {
            break;
        }
    }
    init
}

#[inline]
fn fold_fixed_unordered_runs<const N: usize, B, F>(
    dims: &[usize; N],
    strides: &[isize; N],
    contiguous_len: Option<usize>,
    mut init: B,
    mut f: F,
) -> B
where
    F: FnMut(B, isize, usize, isize) -> B,
{
    let mut ordered_dims = *dims;
    let mut ordered_strides = *strides;
    let (base_start, inner_len, inner_stride, single_run) = if let Some(len) = contiguous_len {
        if len == 0 {
            return init;
        }
        (0_isize, len, 1_isize, true)
    } else if N == 0 {
        (0_isize, 1_usize, 1_isize, true)
    } else {
        for &d in dims {
            if d == 0 {
                return init;
            }
        }
        // Fast path: when the last axis already has unit stride and all other axes
        // have non-zero stride >= 1 (e.g. row-major tiles/windows/chunks), skip the
        // min-axis swap and negative-stride checks.
        let last_stride = strides.last().copied().unwrap_or(0);
        if last_stride == 1 && strides.iter().all(|&s| s != 0) {
            let inner_len = dims.last().copied().unwrap_or(0);
            (0_isize, inner_len, 1_isize, N == 1)
        } else {
            let mut min_axis = N - 1;
            let mut min_abs = strides
                .get(min_axis)
                .map_or(usize::MAX, |s| s.unsigned_abs());
            for (idx, (&d, &s)) in dims.iter().zip(strides.iter()).enumerate() {
                if d > 1 && s.unsigned_abs() < min_abs {
                    min_abs = s.unsigned_abs();
                    min_axis = idx;
                }
            }
            ordered_dims.swap(min_axis, N - 1);
            ordered_strides.swap(min_axis, N - 1);

            let Some(&inner_len) = ordered_dims.last() else {
                return init;
            };
            let Some(&raw_inner_stride) = ordered_strides.last() else {
                return init;
            };
            let (base_start, inner_stride) = if raw_inner_stride < 0
                && inner_len > 1
                && let Some(neg) = raw_inner_stride.checked_neg()
                && let Ok(span) = isize::try_from(inner_len - 1)
                && let Some(start) = span.checked_mul(raw_inner_stride)
            {
                (start, neg)
            } else {
                (0_isize, raw_inner_stride)
            };
            (base_start, inner_len, inner_stride, N == 1)
        }
    };
    let mut coords = [0_usize; N];
    let mut offset = base_start;
    loop {
        init = f(init, offset, inner_len, inner_stride);
        if single_run {
            break;
        }
        let mut axis = N - 1;
        let mut advanced = false;
        while axis > 0 {
            axis -= 1;
            let (Some(coord), Some(&dim), Some(&stride)) = (
                coords.get_mut(axis),
                ordered_dims.get(axis),
                ordered_strides.get(axis),
            ) else {
                break;
            };
            *coord += 1;
            if *coord < dim {
                offset = offset.wrapping_add(stride);
                advanced = true;
                break;
            }
            *coord = 0;
            if let Ok(span) = isize::try_from(dim - 1) {
                offset = offset.wrapping_sub(span.wrapping_mul(stride));
            }
        }
        if !advanced {
            break;
        }
    }
    init
}

unsafe impl<Sh, St> AffineTraversal for StridedLayout<Sh, St>
where
    Self: Layout<Shape = Sh>,
    Sh: Shape,
    St: Strides<NDim = Sh::NDim>,
{
    fn unordered_plan(&self) -> Option<AffinePlan> {
        AffinePlan::normalize_unordered(
            self.shape
                .iter_lens()
                .zip(self.strides.iter_strides())
                .map(|(len, stride)| AffineAxis::new(len, stride)),
        )
    }

    fn ordered_plan(&self, order: Order) -> Option<AffinePlan> {
        AffinePlan::normalize_ordered(
            order,
            self.shape
                .iter_lens()
                .zip(self.strides.iter_strides())
                .map(|(len, stride)| AffineAxis::new(len, stride)),
        )
    }

    fn lane_plan(&self, axis: usize) -> Option<LanePlan> {
        let len = self.shape.axis_len(axis)?;
        let stride = self.strides.axis_stride(axis)?;
        let lane = LaneLayout::try_new(len, stride)?;
        let outer = AffinePlan::normalize_ordered(
            Order::RowMajor,
            self.shape
                .iter_lens()
                .zip(self.strides.iter_strides())
                .enumerate()
                .filter(|&(index, _)| index != axis)
                .map(|(_, (axis_len, axis_stride))| AffineAxis::new(axis_len, axis_stride)),
        )?;
        Some(LanePlan::new(outer, lane))
    }
}

unsafe impl<const N: usize> ExactChunks for StridedLayoutN<N> {
    type Outer = Self;
    type Chunk = Self;

    #[inline]
    fn exact_chunks_plan(&self, chunk_shape: &Self::Shape) -> Option<TilePlan<Self, Self>> {
        let mut outer_shape = [0_usize; N];
        let mut outer_strides = [0_isize; N];
        let mut any_empty = false;
        for ((((&dim, &chunk_dim), &stride), out_dim), out_stride) in self
            .shape
            .as_array()
            .iter()
            .zip(chunk_shape.as_array().iter())
            .zip(self.strides.as_array().iter())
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
            self.strides
        };
        let inner = Self::try_new(*chunk_shape, inner_strides)?;
        Some(TilePlan::new(outer, inner))
    }
}

#[cfg(feature = "alloc")]
unsafe impl ExactChunks for StridedLayoutDyn {
    type Outer = Self;
    type Chunk = Self;

    fn exact_chunks_plan(&self, chunk_shape: &Self::Shape) -> Option<TilePlan<Self, Self>> {
        if self.shape.ndim() != chunk_shape.ndim() {
            return None;
        }
        let mut outer_shape = Vec::with_capacity(self.shape.ndim());
        let mut outer_strides = Vec::with_capacity(self.shape.ndim());
        let mut any_empty = false;
        for ((dim, chunk_dim), stride) in self
            .shape
            .iter_lens()
            .zip(chunk_shape.iter_lens())
            .zip(self.strides.iter_strides())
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
        let outer = Self::try_new(ShapeDyn::from(outer_shape), StridesDyn::from(outer_strides))?;
        let inner = if any_empty {
            self.clone()
        } else {
            Self::try_new(chunk_shape.clone(), self.strides.clone())?
        };
        Some(TilePlan::new(outer, inner))
    }
}

unsafe impl<const N: usize> Windows for StridedLayoutN<N> {
    type Outer = Self;
    type Window = Self;

    #[inline]
    fn windows_plan(&self, window_shape: &Self::Shape) -> Option<TilePlan<Self, Self>> {
        let mut outer_shape = [0_usize; N];
        let mut any_empty = false;
        for ((&dim, &win_dim), out_dim) in self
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
        let (outer_bounds, inner_bounds, inner_strides) = if any_empty {
            (None, None, StridesN::new([0_isize; N]))
        } else {
            (
                Some(compute_offset_bounds_slices(
                    &outer_shape,
                    self.strides.as_slice(),
                )?),
                Some(compute_offset_bounds_slices(
                    window_shape.as_slice(),
                    self.strides.as_slice(),
                )?),
                self.strides,
            )
        };
        let outer = Self {
            shape: ShapeN::new(outer_shape),
            strides: self.strides,
            offset_bounds: outer_bounds,
        };
        let inner = Self {
            shape: *window_shape,
            strides: inner_strides,
            offset_bounds: inner_bounds,
        };
        Some(TilePlan::new(outer, inner))
    }
}

#[cfg(feature = "alloc")]
unsafe impl Windows for StridedLayoutDyn {
    type Outer = Self;
    type Window = Self;

    fn windows_plan(&self, window_shape: &Self::Shape) -> Option<TilePlan<Self, Self>> {
        if self.shape.ndim() != window_shape.ndim() {
            return None;
        }
        let mut outer_shape = Vec::with_capacity(self.shape.ndim());
        let mut any_empty = false;
        for (dim, win_dim) in self.shape.iter_lens().zip(window_shape.iter_lens()) {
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
        let outer = Self::try_new(ShapeDyn::from(outer_shape), self.strides.clone())?;
        let inner = if any_empty {
            self.clone()
        } else {
            Self::try_new(window_shape.clone(), self.strides.clone())?
        };
        Some(TilePlan::new(outer, inner))
    }
}

unsafe impl<Sh, St> AxisChunks for StridedLayout<Sh, St>
where
    Self: Layout<Shape = Sh>,
    Sh: ResizeAxis<Resized = Sh> + Clone,
    St: Strides<NDim = Sh::NDim> + Clone,
{
    fn axis_chunks_plan(&self, axis: usize, chunk_size: usize) -> Option<AxisChunkPlan<Self>> {
        if chunk_size == 0 {
            return None;
        }
        let axis_len = self.shape.axis_len(axis)?;
        let axis_stride = self.strides.axis_stride(axis)?;
        if axis_len == 0 {
            return Some(AxisChunkPlan::new(0, self.clone(), 0, None));
        }

        let full_count = axis_len / chunk_size;
        let rem_len = axis_len % chunk_size;

        let full_chunk = if full_count > 0 {
            let full_shape = self.shape.clone().resize_axis(axis, chunk_size)?;
            Self::try_new(full_shape, self.strides.clone())?
        } else {
            self.clone()
        };

        let chunk_stride = if full_count > 1 || (full_count == 1 && rem_len > 0) {
            isize::try_from(chunk_size).ok()?.checked_mul(axis_stride)?
        } else {
            0
        };

        let remainder = if rem_len > 0 {
            let rem_shape = self.shape.clone().resize_axis(axis, rem_len)?;
            let rem_layout = Self::try_new(rem_shape, self.strides.clone())?;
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

        Some(AxisChunkPlan::new(
            full_count,
            full_chunk,
            chunk_stride,
            remainder,
        ))
    }
}

unsafe impl<Sh, St> AxisWindows for StridedLayout<Sh, St>
where
    Self: Layout<Shape = Sh>,
    Sh: ResizeAxis<Resized = Sh> + Clone,
    St: Strides<NDim = Sh::NDim> + Clone,
{
    type Outer = LaneLayout;
    type Window = Self;

    #[inline]
    fn axis_windows_plan(
        &self,
        axis: usize,
        window_size: usize,
    ) -> Option<TilePlan<Self::Outer, Self::Window>> {
        if window_size == 0 {
            return None;
        }
        let axis_len = self.shape.axis_len(axis)?;
        let axis_stride = self.strides.axis_stride(axis)?;
        if window_size > axis_len {
            let outer = LaneLayout::try_new(0, 0)?;
            return Some(TilePlan::new(outer, self.clone()));
        }
        let count = axis_len - window_size + 1;
        let outer = LaneLayout::try_new(count, axis_stride)?;
        let inner_shape = self.shape.clone().resize_axis(axis, window_size)?;
        let inner = Self::try_new(inner_shape, self.strides.clone())?;
        Some(TilePlan::new(outer, inner))
    }
}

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
    #[inline]
    pub fn try_new(shape: Sh, strides: St) -> Option<Self> {
        if shape.ndim() != strides.ndim() {
            return None;
        }
        let offset_bounds = if shape.iter_lens().any(|len| len == 0) {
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
        let offset_bounds = contiguous_offset_bounds(shape.as_slice(), &strides, order)?;
        Some(Self {
            shape,
            strides: StridesN::new(strides),
            offset_bounds,
        })
    }
}

#[cfg(feature = "alloc")]
impl StridedLayoutDyn {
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
        let offset_bounds = contiguous_offset_bounds(shape.as_slice(), &strides, order)?;
        Some(Self {
            shape,
            strides: StridesDyn::from(strides),
            offset_bounds,
        })
    }
}

fn contiguous_offset_bounds(
    shape: &[usize],
    strides: &[isize],
    order: Order,
) -> Option<OffsetBounds> {
    let outer = match order {
        Order::RowMajor => shape.first().zip(strides.first()),
        Order::ColMajor => shape.last().zip(strides.last()),
    };
    let Some((&outer_len, &outer_stride)) = outer else {
        return Some(Some((0, 0)));
    };
    if outer_len == 0 || outer_stride == 0 {
        return Some(None);
    }
    let outer_span = isize::try_from(outer_len - 1)
        .ok()?
        .checked_mul(outer_stride)?;
    let max_offset = outer_span.checked_add(outer_stride - 1)?;
    Some(Some((0, max_offset)))
}

#[derive(Debug, Clone)]
pub struct StridedOffsets<const N: usize> {
    shape: ShapeN<N>,
    strides: [isize; N],
    index: Option<[usize; N]>,
    offset: isize,
}

impl<const N: usize> StridedOffsets<N> {
    fn new(layout: &StridedLayoutN<N>, order: Order) -> Self {
        let index = layout
            .shape
            .as_array()
            .iter()
            .all(|len| *len > 0)
            .then_some([0; N]);
        let mut shape = layout.shape;
        let mut strides = layout.strides.into_array();
        if order == Order::ColMajor {
            shape = shape.reverse_axes();
            strides.reverse();
        }
        Self {
            shape,
            strides,
            index,
            offset: 0,
        }
    }
}

impl<const N: usize> Iterator for StridedOffsets<N> {
    type Item = isize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let index = self.index.as_mut()?;
        let current = self.offset;
        if let (Some(last_idx), Some(&last_len), Some(&last_stride)) = (
            index.last_mut(),
            self.shape.as_array().last(),
            self.strides.last(),
        ) && *last_idx + 1 < last_len
        {
            *last_idx += 1;
            self.offset += last_stride;
            return Some(current);
        }
        if !advance_offsets(
            self.shape.as_slice(),
            &self.strides,
            index,
            &mut self.offset,
        ) {
            self.index = None;
        }
        Some(current)
    }

    #[inline]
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
    shape: alloc::borrow::Cow<'a, [usize]>,
    strides: alloc::borrow::Cow<'a, [isize]>,
    index: Option<Vec<usize>>,
    offset: isize,
}

#[cfg(feature = "alloc")]
impl<'a> StridedOffsetsDyn<'a> {
    fn new(layout: &'a StridedLayoutDyn, order: Order) -> Self {
        let mut shape = alloc::borrow::Cow::Borrowed(layout.shape.as_slice());
        let mut strides = alloc::borrow::Cow::Borrowed(layout.strides.as_slice());
        if order == Order::ColMajor {
            shape = alloc::borrow::Cow::Owned(shape.iter().rev().copied().collect());
            strides = alloc::borrow::Cow::Owned(strides.iter().rev().copied().collect());
        }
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
        if !advance_offsets(&self.shape, &self.strides, index, &mut self.offset) {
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
        fold_strided_offsets(&self.shape, &self.strides, &mut index, self.offset, init, f)
    }
}

#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct IntoStridedOffsetsDyn {
    shape: ShapeDyn,
    strides: StridesDyn,
    index: Option<Vec<usize>>,
    offset: isize,
}

#[cfg(feature = "alloc")]
impl IntoStridedOffsetsDyn {
    fn new(layout: StridedLayoutDyn, order: Order) -> Self {
        let index = layout
            .shape
            .as_slice()
            .iter()
            .all(|len| *len > 0)
            .then(|| vec![0_usize; layout.shape.as_slice().len()]);
        let mut shape = layout.shape;
        let mut strides = layout.strides;
        if order == Order::ColMajor {
            shape = shape.reverse_axes();
            strides = strides.reverse_axes();
        }
        Self {
            shape,
            strides,
            index,
            offset: 0,
        }
    }
}

#[cfg(feature = "alloc")]
impl Iterator for IntoStridedOffsetsDyn {
    type Item = isize;

    fn next(&mut self) -> Option<Self::Item> {
        let index = self.index.as_mut()?;
        let current = self.offset;
        if !advance_offsets(
            self.shape.as_slice(),
            self.strides.as_slice(),
            index,
            &mut self.offset,
        ) {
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
        fold_strided_offsets(
            self.shape.as_slice(),
            self.strides.as_slice(),
            &mut index,
            self.offset,
            init,
            f,
        )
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

fn compute_offset_bounds_slices(shape: &[usize], strides: &[isize]) -> Option<(isize, isize)> {
    let mut min = 0_isize;
    let mut max = 0_isize;
    for (&len, &stride) in shape.iter().zip(strides.iter()) {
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

fn compute_offset_bounds<Sh: Shape, St: Strides>(
    shape: &Sh,
    strides: &St,
) -> Option<(isize, isize)> {
    let mut min = 0_isize;
    let mut max = 0_isize;
    for (len, stride) in shape.iter_lens().zip(strides.iter_strides()) {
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

#[inline]
fn forward_contiguous_len<S: Shape + ?Sized>(shape: &S, strides: &[isize]) -> Option<usize> {
    contiguous_len_in_order(shape, strides, Order::RowMajor)
}

fn contiguous_len_in_order<S: Shape + ?Sized>(
    shape: &S,
    strides: &[isize],
    order: Order,
) -> Option<usize> {
    let len = shape.size()?;
    let ndim = shape.ndim();
    if len == 0 || ndim == 0 {
        return Some(len);
    }

    let mut inner_len = 1_usize;
    for pos in 0..ndim {
        let axis = match order {
            Order::RowMajor => ndim - 1 - pos,
            Order::ColMajor => pos,
        };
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

unsafe impl<const N: usize> Layout for StridedLayoutN<N> {
    type Offsets<'a>
        = StridedOffsets<N>
    where
        Self: 'a;

    type IntoOffsets = StridedOffsets<N>;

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

    #[inline]
    fn forward_contiguous_len(&self) -> Option<usize> {
        forward_contiguous_len(&self.shape, self.strides.as_slice())
    }

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.strides.axis_stride(axis)
    }

    fn offsets(&self, order: Order) -> Self::Offsets<'_> {
        StridedOffsets::new(self, order)
    }

    fn into_offsets(self, order: Order) -> Self::IntoOffsets {
        StridedOffsets::new(&self, order)
    }

    #[inline]
    fn fold_ordered_runs<B, F>(&self, order: Order, init: B, f: F) -> B
    where
        F: FnMut(B, isize, usize, isize) -> B,
    {
        fold_fixed_ordered_runs(
            order,
            self.shape.as_array(),
            self.strides.as_array(),
            self.forward_contiguous_len(),
            init,
            f,
        )
    }

    #[inline]
    fn fold_unordered_runs<B, F>(&self, init: B, f: F) -> B
    where
        F: FnMut(B, isize, usize, isize) -> B,
    {
        fold_fixed_unordered_runs(
            self.shape.as_array(),
            self.strides.as_array(),
            self.forward_contiguous_len(),
            init,
            f,
        )
    }
}

#[cfg(feature = "alloc")]
unsafe impl Layout for StridedLayoutDyn {
    type Offsets<'a>
        = StridedOffsetsDyn<'a>
    where
        Self: 'a;

    type IntoOffsets = IntoStridedOffsetsDyn;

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

    #[inline]
    fn forward_contiguous_len(&self) -> Option<usize> {
        forward_contiguous_len(&self.shape, self.strides.as_slice())
    }

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.strides.axis_stride(axis)
    }

    fn offsets(&self, order: Order) -> Self::Offsets<'_> {
        StridedOffsetsDyn::new(self, order)
    }

    fn into_offsets(self, order: Order) -> Self::IntoOffsets {
        IntoStridedOffsetsDyn::new(self, order)
    }

    #[inline]
    fn fold_ordered_runs<B, F>(&self, order: Order, init: B, mut f: F) -> B
    where
        F: FnMut(B, isize, usize, isize) -> B,
    {
        if let Some(len) = contiguous_len_in_order(&self.shape, self.strides.as_slice(), order) {
            if len == 0 {
                return init;
            }
            return f(init, 0, len, 1);
        }
        if let Some(plan) = self.ordered_plan(order) {
            return plan.fold_runs(init, &mut f);
        }
        self.offsets(order)
            .fold(init, |acc, offset| f(acc, offset, 1, 1))
    }

    #[inline]
    fn fold_unordered_runs<B, F>(&self, init: B, mut f: F) -> B
    where
        F: FnMut(B, isize, usize, isize) -> B,
    {
        if let Some(len) = self.forward_contiguous_len() {
            if len == 0 {
                return init;
            }
            return f(init, 0, len, 1);
        }
        if let Some(plan) = self.unordered_plan() {
            if let Some((repeated, other)) = plan.axes().split_last()
                && repeated.stride() == 0
                && !other.is_empty()
                && let Some(plan) = AffinePlan::try_from_axes(plan.base_offset(), other)
            {
                return plan.fold_runs(init, |acc, start, len, stride| {
                    (0..len).fold(acc, |acc, index| {
                        let offset = start.wrapping_add(index.cast_signed().wrapping_mul(stride));
                        f(acc, offset, repeated.len(), 0)
                    })
                });
            }
            return plan.fold_runs(init, &mut f);
        }
        self.offsets(Order::RowMajor)
            .fold(init, |acc, offset| f(acc, offset, 1, 1))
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

fn normalize_signed_bound(bound: isize, axis_len: usize) -> Option<usize> {
    if bound >= 0 {
        let pos = bound.cast_unsigned();
        (pos <= axis_len).then_some(pos)
    } else {
        axis_len.checked_sub(bound.unsigned_abs())
    }
}

fn normalize_signed_inclusive_end(bound: isize, axis_len: usize) -> Option<usize> {
    let pos = normalize_signed_bound(bound, axis_len)?;
    let end = pos.checked_add(1)?;
    (end <= axis_len).then_some(end)
}

type OffsetBounds = Option<(isize, isize)>;

fn compute_invert(
    offset_bounds: OffsetBounds,
    len: usize,
    stride: isize,
) -> Option<(isize, OffsetBounds, isize)> {
    if len <= 1 || offset_bounds.is_none() {
        return Some((stride, offset_bounds, 0));
    }
    let steps = len.checked_sub(1)?;
    let steps = isize::try_from(steps).ok()?;
    let translation = steps.checked_mul(stride)?;
    let inverted_stride = stride.checked_neg()?;
    let (min, max) = offset_bounds?;
    let next_bounds = Some((min.checked_sub(translation)?, max.checked_sub(translation)?));
    Some((inverted_stride, next_bounds, translation))
}

fn compute_slice_range(
    offset_bounds: OffsetBounds,
    axis_len: usize,
    stride: isize,
    start: usize,
    end: usize,
) -> Option<(usize, OffsetBounds, isize)> {
    if end > axis_len || start > end {
        return None;
    }
    let new_len = end - start;
    if new_len == 0 || offset_bounds.is_none() {
        return Some((new_len, None, 0));
    }
    let translation = isize::try_from(start).ok()?.checked_mul(stride)?;
    let bounds = update_bounds_for_axis(offset_bounds?, axis_len, stride, new_len, stride)?;
    Some((new_len, Some(bounds), translation))
}

fn compute_step(
    offset_bounds: OffsetBounds,
    axis_len: usize,
    old_stride: isize,
    step: isize,
) -> Option<(usize, isize, OffsetBounds, isize)> {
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

    if new_len == 0 || offset_bounds.is_none() {
        return Some((new_len, old_stride, None, 0));
    }

    let first = if step > 0 { 0 } else { axis_len - 1 };
    let translation = isize::try_from(first).ok()?.checked_mul(old_stride)?;
    let new_stride = if new_len <= 1 {
        old_stride
    } else {
        old_stride.checked_mul(step)?
    };
    let bounds = update_bounds_for_axis(offset_bounds?, axis_len, old_stride, new_len, new_stride)?;
    Some((new_len, new_stride, Some(bounds), translation))
}

fn compute_split_at(
    offset_bounds: OffsetBounds,
    axis_len: usize,
    stride: isize,
    index: usize,
) -> Option<(OffsetBounds, OffsetBounds, isize)> {
    if index > axis_len {
        return None;
    }
    let left_len = index;
    let right_len = axis_len - index;
    let Some((mut base_min, mut base_max)) = offset_bounds else {
        return Some((None, None, 0));
    };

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
    Some((left_bounds, right_bounds, right_translation))
}

impl<const N: usize> StridedLayoutN<N> {
    fn slice_axis_bounds(self, axis: usize, start: usize, end: usize) -> Option<(Self, isize)> {
        let axis_len = self.shape.axis_len(axis)?;
        let stride = self.strides.axis_stride(axis)?;
        let (new_len, offset_bounds, translation) =
            compute_slice_range(self.offset_bounds, axis_len, stride, start, end)?;
        let shape = self.shape.with_value(axis, new_len)?;
        Some((
            Self {
                shape,
                strides: self.strides,
                offset_bounds,
            },
            translation,
        ))
    }
}

#[cfg(feature = "alloc")]
impl StridedLayoutDyn {
    fn slice_axis_bounds(self, axis: usize, start: usize, end: usize) -> Option<(Self, isize)> {
        let axis_len = self.shape.axis_len(axis)?;
        let stride = self.strides.axis_stride(axis)?;
        let (new_len, offset_bounds, translation) =
            compute_slice_range(self.offset_bounds, axis_len, stride, start, end)?;
        let shape = self.shape.with_value(axis, new_len)?;
        Some((
            Self {
                shape,
                strides: self.strides,
                offset_bounds,
            },
            translation,
        ))
    }
}

impl<const N: usize> ReorderAxes for StridedLayoutN<N> {
    type Reordered = Self;

    fn reverse_axes(self) -> Self::Reordered {
        Self {
            shape: self.shape.reverse_axes(),
            strides: self.strides.reverse_axes(),
            offset_bounds: self.offset_bounds,
        }
    }

    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered> {
        let shape = self.shape.swap_axes(first, second)?;
        let strides = self.strides.swap_axes(first, second)?;
        Some(Self {
            shape,
            strides,
            offset_bounds: self.offset_bounds,
        })
    }

    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered> {
        let shape = self.shape.permute_axes(order)?;
        let strides = self.strides.permute_axes(order)?;
        Some(Self {
            shape,
            strides,
            offset_bounds: self.offset_bounds,
        })
    }
}

#[cfg(feature = "alloc")]
impl ReorderAxes for StridedLayoutDyn {
    type Reordered = Self;

    fn reverse_axes(self) -> Self::Reordered {
        Self {
            shape: self.shape.reverse_axes(),
            strides: self.strides.reverse_axes(),
            offset_bounds: self.offset_bounds,
        }
    }

    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered> {
        let shape = self.shape.swap_axes(first, second)?;
        let strides = self.strides.swap_axes(first, second)?;
        Some(Self {
            shape,
            strides,
            offset_bounds: self.offset_bounds,
        })
    }

    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered> {
        let shape = self.shape.permute_axes(order)?;
        let strides = self.strides.permute_axes(order)?;
        Some(Self {
            shape,
            strides,
            offset_bounds: self.offset_bounds,
        })
    }
}

impl<const N: usize> InvertAxis for StridedLayoutN<N> {
    type Inverted = Self;

    fn invert_axis(self, axis: usize) -> Option<(Self::Inverted, isize)> {
        let len = self.shape.axis_len(axis)?;
        let stride = self.strides.axis_stride(axis)?;
        let (next_stride, offset_bounds, translation) =
            compute_invert(self.offset_bounds, len, stride)?;
        let strides = self.strides.with_value(axis, next_stride)?;
        Some((
            Self {
                shape: self.shape,
                strides,
                offset_bounds,
            },
            translation,
        ))
    }
}

#[cfg(feature = "alloc")]
impl InvertAxis for StridedLayoutDyn {
    type Inverted = Self;

    fn invert_axis(self, axis: usize) -> Option<(Self::Inverted, isize)> {
        let len = self.shape.axis_len(axis)?;
        let stride = self.strides.axis_stride(axis)?;
        let (next_stride, offset_bounds, translation) =
            compute_invert(self.offset_bounds, len, stride)?;
        let strides = self.strides.with_value(axis, next_stride)?;
        Some((
            Self {
                shape: self.shape,
                strides,
                offset_bounds,
            },
            translation,
        ))
    }
}

unsafe impl<const N: usize> StepAxis for StridedLayoutN<N> {
    type Stepped = Self;

    #[inline]
    fn step_axis(self, axis: usize, step: isize) -> Option<(Self::Stepped, isize)> {
        let axis_len = self.shape.axis_len(axis)?;
        let old_stride = self.strides.axis_stride(axis)?;
        let (new_len, new_stride, offset_bounds, translation) =
            compute_step(self.offset_bounds, axis_len, old_stride, step)?;
        let shape = self.shape.with_value(axis, new_len)?;
        let strides = self.strides.with_value(axis, new_stride)?;
        Some((
            Self {
                shape,
                strides,
                offset_bounds,
            },
            translation,
        ))
    }
}

#[cfg(feature = "alloc")]
unsafe impl StepAxis for StridedLayoutDyn {
    type Stepped = Self;

    fn step_axis(self, axis: usize, step: isize) -> Option<(Self::Stepped, isize)> {
        let axis_len = self.shape.axis_len(axis)?;
        let old_stride = self.strides.axis_stride(axis)?;
        let (new_len, new_stride, offset_bounds, translation) =
            compute_step(self.offset_bounds, axis_len, old_stride, step)?;
        let shape = self.shape.with_value(axis, new_len)?;
        let strides = self.strides.with_value(axis, new_stride)?;
        Some((
            Self {
                shape,
                strides,
                offset_bounds,
            },
            translation,
        ))
    }
}

impl<const N: usize> SplitAt for StridedLayoutN<N> {
    type Part = Self;

    fn split_at(self, axis: usize, index: usize) -> Option<SplitLayouts<Self::Part>> {
        let axis_len = self.shape.axis_len(axis)?;
        let stride = self.strides.axis_stride(axis)?;
        let (left_bounds, right_bounds, right_translation) =
            compute_split_at(self.offset_bounds, axis_len, stride, index)?;
        let left_shape = self.shape.with_value(axis, index)?;
        let right_shape = self.shape.with_value(axis, axis_len - index)?;
        Some(SplitLayouts::new(
            Self {
                shape: left_shape,
                strides: self.strides,
                offset_bounds: left_bounds,
            },
            Self {
                shape: right_shape,
                strides: self.strides,
                offset_bounds: right_bounds,
            },
            right_translation,
        ))
    }
}

#[cfg(feature = "alloc")]
impl SplitAt for StridedLayoutDyn {
    type Part = Self;

    fn split_at(self, axis: usize, index: usize) -> Option<SplitLayouts<Self::Part>> {
        let axis_len = self.shape.axis_len(axis)?;
        let stride = self.strides.axis_stride(axis)?;
        let (left_bounds, right_bounds, right_translation) =
            compute_split_at(self.offset_bounds, axis_len, stride, index)?;
        let left_shape = self.shape.clone().with_value(axis, index)?;
        let right_shape = self.shape.with_value(axis, axis_len - index)?;
        Some(SplitLayouts::new(
            Self {
                shape: left_shape,
                strides: self.strides.clone(),
                offset_bounds: left_bounds,
            },
            Self {
                shape: right_shape,
                strides: self.strides,
                offset_bounds: right_bounds,
            },
            right_translation,
        ))
    }
}

macro_rules! impl_strided_slice_axis {
    ([$($generics:tt)*], $layout:ty) => {
        impl<$($generics)*> SliceAxis<RangeFull> for $layout {
            type Sliced = Self;

            fn slice_axis(self, axis: usize, _slice: RangeFull) -> Option<(Self::Sliced, isize)> {
                if axis >= self.ndim() {
                    return None;
                }
                Some((self, 0))
            }
        }

        impl<$($generics)*> SliceAxis<Range<usize>> for $layout {
            type Sliced = Self;

            fn slice_axis(self, axis: usize, slice: Range<usize>) -> Option<(Self::Sliced, isize)> {
                self.slice_axis_bounds(axis, slice.start, slice.end)
            }
        }

        impl<$($generics)*> SliceAxis<RangeFrom<usize>> for $layout {
            type Sliced = Self;

            fn slice_axis(
                self,
                axis: usize,
                slice: RangeFrom<usize>,
            ) -> Option<(Self::Sliced, isize)> {
                let axis_len = self.shape.axis_len(axis)?;
                self.slice_axis_bounds(axis, slice.start, axis_len)
            }
        }

        impl<$($generics)*> SliceAxis<RangeTo<usize>> for $layout {
            type Sliced = Self;

            fn slice_axis(
                self,
                axis: usize,
                slice: RangeTo<usize>,
            ) -> Option<(Self::Sliced, isize)> {
                self.slice_axis_bounds(axis, 0, slice.end)
            }
        }

        impl<$($generics)*> SliceAxis<RangeInclusive<usize>> for $layout {
            type Sliced = Self;

            fn slice_axis(
                self,
                axis: usize,
                slice: RangeInclusive<usize>,
            ) -> Option<(Self::Sliced, isize)> {
                let start = *slice.start();
                let end_incl = *slice.end();
                if start > end_incl {
                    return None;
                }
                let end = end_incl.checked_add(1)?;
                self.slice_axis_bounds(axis, start, end)
            }
        }

        impl<$($generics)*> SliceAxis<RangeToInclusive<usize>> for $layout {
            type Sliced = Self;

            fn slice_axis(
                self,
                axis: usize,
                slice: RangeToInclusive<usize>,
            ) -> Option<(Self::Sliced, isize)> {
                let end = slice.end.checked_add(1)?;
                self.slice_axis_bounds(axis, 0, end)
            }
        }

        impl<$($generics)*> SliceAxis<Range<isize>> for $layout {
            type Sliced = Self;

            fn slice_axis(self, axis: usize, slice: Range<isize>) -> Option<(Self::Sliced, isize)> {
                let axis_len = self.shape.axis_len(axis)?;
                let start = normalize_signed_bound(slice.start, axis_len)?;
                let end = normalize_signed_bound(slice.end, axis_len)?;
                self.slice_axis_bounds(axis, start, end)
            }
        }

        impl<$($generics)*> SliceAxis<RangeFrom<isize>> for $layout {
            type Sliced = Self;

            fn slice_axis(
                self,
                axis: usize,
                slice: RangeFrom<isize>,
            ) -> Option<(Self::Sliced, isize)> {
                let axis_len = self.shape.axis_len(axis)?;
                let start = normalize_signed_bound(slice.start, axis_len)?;
                self.slice_axis_bounds(axis, start, axis_len)
            }
        }

        impl<$($generics)*> SliceAxis<RangeTo<isize>> for $layout {
            type Sliced = Self;

            fn slice_axis(
                self,
                axis: usize,
                slice: RangeTo<isize>,
            ) -> Option<(Self::Sliced, isize)> {
                let axis_len = self.shape.axis_len(axis)?;
                let end = normalize_signed_bound(slice.end, axis_len)?;
                self.slice_axis_bounds(axis, 0, end)
            }
        }

        impl<$($generics)*> SliceAxis<RangeInclusive<isize>> for $layout {
            type Sliced = Self;

            fn slice_axis(
                self,
                axis: usize,
                slice: RangeInclusive<isize>,
            ) -> Option<(Self::Sliced, isize)> {
                let axis_len = self.shape.axis_len(axis)?;
                let start = normalize_signed_bound(*slice.start(), axis_len)?;
                let end = normalize_signed_inclusive_end(*slice.end(), axis_len)?;
                if start >= end {
                    return None;
                }
                self.slice_axis_bounds(axis, start, end)
            }
        }

        impl<$($generics)*> SliceAxis<RangeToInclusive<isize>> for $layout {
            type Sliced = Self;

            fn slice_axis(
                self,
                axis: usize,
                slice: RangeToInclusive<isize>,
            ) -> Option<(Self::Sliced, isize)> {
                let axis_len = self.shape.axis_len(axis)?;
                let end = normalize_signed_inclusive_end(slice.end, axis_len)?;
                self.slice_axis_bounds(axis, 0, end)
            }
        }
    };
}

impl_strided_slice_axis!([const N: usize], StridedLayoutN<N>);

#[cfg(feature = "alloc")]
impl_strided_slice_axis!([], StridedLayoutDyn);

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

fn fill_broadcast_strides(
    src_shape: &[usize],
    src_strides: &[isize],
    dst_shape: &[usize],
    dst_strides: &mut [isize],
) -> Option<bool> {
    let pad = dst_shape.len().checked_sub(src_shape.len())?;
    let mut dst_has_zero = false;

    for (dst_len, dst_stride) in dst_shape.iter().zip(dst_strides.iter_mut()).take(pad) {
        dst_has_zero |= *dst_len == 0;
        *dst_stride = 0;
    }

    for ((src_len, src_stride), (dst_len, dst_stride)) in src_shape
        .iter()
        .zip(src_strides.iter())
        .zip(dst_shape.iter().zip(dst_strides.iter_mut()).skip(pad))
    {
        dst_has_zero |= *dst_len == 0;
        if *src_len == *dst_len {
            *dst_stride = *src_stride;
        } else if *src_len == 1 {
            *dst_stride = 0;
        } else {
            return None;
        }
    }

    Some(dst_has_zero)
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
            offset_bounds: self.offset_bounds,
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

        let new_bounds = match self.offset_bounds {
            None => None,
            Some(bounds) => Some(update_bounds_for_axis(bounds, len, stride, 1, 0)?),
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
                offset_bounds: new_bounds,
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
            offset_bounds: self.offset_bounds,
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
            offset_bounds: self.offset_bounds,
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
            unsafe impl Lanes for StridedLayoutN<$higher> {
                type Outer = StridedLayoutN<$lower>;
                type Lane = LaneLayout;

                fn lanes_plan(&self, axis: usize) -> Option<TilePlan<Self::Outer, Self::Lane>> {
                    let len = self.shape.axis_len(axis)?;
                    let stride = self.strides.axis_stride(axis)?;
                    let lane = LaneLayout::try_new(len, stride)?;
                    let (outer_shape, outer_strides) =
                        remove_axis_fixed::<$higher, $lower>(
                            self.shape.as_array(),
                            self.strides.as_array(),
                            axis,
                        )?;
                    let outer = StridedLayoutN::<$lower>::try_new(
                        ShapeN::new(outer_shape),
                        StridesN::new(outer_strides),
                    )?;
                    Some(TilePlan::new(outer, lane))
                }
            }

            unsafe impl IndexAxis for StridedLayoutN<$higher> {
                type Indexed = StridedLayoutN<$lower>;

                fn index_axis(self, axis: usize, index: usize) -> Option<(Self::Indexed, isize)> {
                    self.index_axis_into(axis, index)
                }

                #[inline]
                fn axis_uniform_step(&self, axis: usize) -> Option<(Self::Indexed, isize)> {
                    let stride = self.strides.axis_stride(axis)?;
                    let (sub, _) = (*self).index_axis_into(axis, 0)?;
                    Some((sub, stride))
                }
            }

            impl InsertAxis for StridedLayoutN<$lower> {
                type Inserted = StridedLayoutN<$higher>;

                fn insert_axis(self, axis: usize) -> Option<Self::Inserted> {
                    self.insert_axis_into(axis)
                }
            }

            impl MergeAxes for StridedLayoutN<$higher> {
                type Merged = StridedLayoutN<$lower>;

                fn merge_axes(self, take: usize, into: usize) -> Option<Self::Merged> {
                    self.merge_axes_into(take, into)
                }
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
            offset_bounds: self.offset_bounds,
        })
    }
}

#[cfg(feature = "alloc")]
unsafe impl Lanes for StridedLayoutDyn {
    type Outer = Self;
    type Lane = LaneLayout;

    fn lanes_plan(&self, axis: usize) -> Option<TilePlan<Self::Outer, Self::Lane>> {
        let len = self.shape.axis_len(axis)?;
        let stride = self.strides.axis_stride(axis)?;
        let lane = LaneLayout::try_new(len, stride)?;
        let mut shape = Vec::from(self.shape.as_slice());
        let mut strides = Vec::from(self.strides.as_slice());
        shape.remove(axis);
        strides.remove(axis);
        let outer = Self::try_new(ShapeDyn::from(shape), StridesDyn::from(strides))?;
        Some(TilePlan::new(outer, lane))
    }
}

#[cfg(feature = "alloc")]
unsafe impl IndexAxis for StridedLayoutDyn {
    type Indexed = Self;

    fn index_axis(self, axis: usize, index: usize) -> Option<(Self::Indexed, isize)> {
        let len = *self.shape.as_slice().get(axis)?;
        if index >= len {
            return None;
        }
        let stride = *self.strides.as_slice().get(axis)?;
        let translation = checked_signed_mul(index, stride)?;

        let new_bounds = match self.offset_bounds {
            None => None,
            Some(bounds) => Some(update_bounds_for_axis(bounds, len, stride, 1, 0)?),
        };

        let mut shape = Vec::from(self.shape.into_boxed_slice());
        let mut strides = Vec::from(self.strides.into_boxed_slice());
        shape.remove(axis);
        strides.remove(axis);

        Some((
            Self {
                shape: ShapeDyn::from(shape),
                strides: StridesDyn::from(strides),
                offset_bounds: new_bounds,
            },
            translation,
        ))
    }

    #[inline]
    fn axis_uniform_step(&self, axis: usize) -> Option<(Self::Indexed, isize)> {
        let stride = self.strides.axis_stride(axis)?;
        let (sub, _) = self.clone().index_axis(axis, 0)?;
        Some((sub, stride))
    }
}

#[cfg(feature = "alloc")]
impl InsertAxis for StridedLayoutDyn {
    type Inserted = Self;

    fn insert_axis(self, axis: usize) -> Option<Self::Inserted> {
        if axis > self.ndim() {
            return None;
        }

        let src_shape = self.shape.as_slice();
        let src_strides = self.strides.as_slice();
        let new_ndim = src_shape.len() + 1;
        let mut shape = Vec::with_capacity(new_ndim);
        let mut strides = Vec::with_capacity(new_ndim);
        shape.extend_from_slice(src_shape.get(..axis)?);
        shape.push(1);
        shape.extend_from_slice(src_shape.get(axis..)?);
        strides.extend_from_slice(src_strides.get(..axis)?);
        strides.push(0);
        strides.extend_from_slice(src_strides.get(axis..)?);

        Some(Self {
            shape: ShapeDyn::from(shape),
            strides: StridesDyn::from(strides),
            offset_bounds: self.offset_bounds,
        })
    }
}

#[cfg(feature = "alloc")]
impl MergeAxes for StridedLayoutDyn {
    type Merged = Self;

    fn merge_axes(self, take: usize, into: usize) -> Option<Self::Merged> {
        let ndim = self.ndim();
        if take >= ndim || into >= ndim || take == into {
            return None;
        }

        let len_take = *self.shape.as_slice().get(take)?;
        let stride_take = *self.strides.as_slice().get(take)?;
        let len_into = *self.shape.as_slice().get(into)?;
        let stride_into = *self.strides.as_slice().get(into)?;
        let (merged_len, merged_stride) =
            compute_merge_axis(len_take, stride_take, len_into, stride_into)?;

        let mut shape = Vec::from(self.shape.into_boxed_slice());
        let mut strides = Vec::from(self.strides.into_boxed_slice());
        *shape.get_mut(into)? = merged_len;
        *strides.get_mut(into)? = merged_stride;
        shape.remove(take);
        strides.remove(take);

        Some(Self {
            shape: ShapeDyn::from(shape),
            strides: StridesDyn::from(strides),
            offset_bounds: self.offset_bounds,
        })
    }
}

unsafe impl<const N: usize, const M: usize> Broadcast<ShapeN<M>> for StridedLayoutN<N> {
    type Broadcasted = StridedLayoutN<M>;

    fn broadcast_to(self, target: ShapeN<M>) -> Option<Self::Broadcasted> {
        let mut strides = [0; M];
        let dst_has_zero = fill_broadcast_strides(
            self.shape.as_array(),
            self.strides.as_array(),
            target.as_array(),
            &mut strides,
        )?;
        let offset_bounds = if dst_has_zero {
            None
        } else {
            self.offset_bounds
        };

        Some(StridedLayout {
            shape: target,
            strides: StridesN::new(strides),
            offset_bounds,
        })
    }
}

#[cfg(feature = "alloc")]
unsafe impl<const N: usize> Broadcast<ShapeDyn> for StridedLayoutN<N> {
    type Broadcasted = StridedLayoutDyn;

    fn broadcast_to(self, target: ShapeDyn) -> Option<Self::Broadcasted> {
        let mut strides = vec![0; target.ndim()];
        let dst_has_zero = fill_broadcast_strides(
            self.shape.as_array(),
            self.strides.as_array(),
            target.as_slice(),
            &mut strides,
        )?;
        let offset_bounds = if dst_has_zero {
            None
        } else {
            self.offset_bounds
        };

        Some(StridedLayout {
            shape: target,
            strides: StridesDyn::from(strides),
            offset_bounds,
        })
    }
}

#[cfg(feature = "alloc")]
unsafe impl<const M: usize> Broadcast<ShapeN<M>> for StridedLayoutDyn {
    type Broadcasted = StridedLayoutN<M>;

    fn broadcast_to(self, target: ShapeN<M>) -> Option<Self::Broadcasted> {
        let mut strides = [0; M];
        let dst_has_zero = fill_broadcast_strides(
            self.shape.as_slice(),
            self.strides.as_slice(),
            target.as_array(),
            &mut strides,
        )?;
        let offset_bounds = if dst_has_zero {
            None
        } else {
            self.offset_bounds
        };

        Some(StridedLayout {
            shape: target,
            strides: StridesN::new(strides),
            offset_bounds,
        })
    }
}

#[cfg(feature = "alloc")]
unsafe impl Broadcast<ShapeDyn> for StridedLayoutDyn {
    type Broadcasted = Self;

    fn broadcast_to(self, target: ShapeDyn) -> Option<Self::Broadcasted> {
        let mut strides = vec![0; target.ndim()];
        let dst_has_zero = fill_broadcast_strides(
            self.shape.as_slice(),
            self.strides.as_slice(),
            target.as_slice(),
            &mut strides,
        )?;
        let offset_bounds = if dst_has_zero {
            None
        } else {
            self.offset_bounds
        };

        Some(Self {
            shape: target,
            strides: StridesDyn::from(strides),
            offset_bounds,
        })
    }
}

impl<const N: usize, const M: usize> Reshape<ShapeN<M>> for StridedLayoutN<N> {
    type Reshaped = StridedLayoutN<M>;

    fn reshape(self, target: ShapeN<M>) -> Option<Self::Reshaped> {
        let src_size = self.shape.size()?;
        let dst_size = target.size()?;
        if src_size != dst_size {
            return None;
        }
        let mut strides = [0; M];
        if src_size == 0 {
            return Some(StridedLayout {
                shape: target,
                strides: StridesN::new(strides),
                offset_bounds: None,
            });
        }
        compute_reshape_strides(
            self.shape.as_array(),
            self.strides.as_array(),
            target.as_array(),
            &mut strides,
        )?;
        Some(StridedLayout {
            shape: target,
            strides: StridesN::new(strides),
            offset_bounds: self.offset_bounds,
        })
    }
}

#[cfg(feature = "alloc")]
impl<const N: usize> Reshape<ShapeDyn> for StridedLayoutN<N> {
    type Reshaped = StridedLayoutDyn;

    fn reshape(self, target: ShapeDyn) -> Option<Self::Reshaped> {
        let src_size = self.shape.size()?;
        let dst_size = target.size()?;
        if src_size != dst_size {
            return None;
        }
        let mut strides = vec![0; target.ndim()];
        if src_size == 0 {
            return Some(StridedLayout {
                shape: target,
                strides: StridesDyn::from(strides),
                offset_bounds: None,
            });
        }
        compute_reshape_strides(
            self.shape.as_array(),
            self.strides.as_array(),
            target.as_slice(),
            &mut strides,
        )?;
        Some(StridedLayout {
            shape: target,
            strides: StridesDyn::from(strides),
            offset_bounds: self.offset_bounds,
        })
    }
}

#[cfg(feature = "alloc")]
impl<const M: usize> Reshape<ShapeN<M>> for StridedLayoutDyn {
    type Reshaped = StridedLayoutN<M>;

    fn reshape(self, target: ShapeN<M>) -> Option<Self::Reshaped> {
        let src_size = self.shape.size()?;
        let dst_size = target.size()?;
        if src_size != dst_size {
            return None;
        }
        let mut strides = [0; M];
        if src_size == 0 {
            return Some(StridedLayout {
                shape: target,
                strides: StridesN::new(strides),
                offset_bounds: None,
            });
        }
        compute_reshape_strides(
            self.shape.as_slice(),
            self.strides.as_slice(),
            target.as_array(),
            &mut strides,
        )?;
        Some(StridedLayout {
            shape: target,
            strides: StridesN::new(strides),
            offset_bounds: self.offset_bounds,
        })
    }
}

#[cfg(feature = "alloc")]
impl Reshape<ShapeDyn> for StridedLayoutDyn {
    type Reshaped = Self;

    fn reshape(self, target: ShapeDyn) -> Option<Self::Reshaped> {
        let src_size = self.shape.size()?;
        let dst_size = target.size()?;
        if src_size != dst_size {
            return None;
        }
        let mut strides = vec![0; target.ndim()];
        if src_size == 0 {
            return Some(Self {
                shape: target,
                strides: StridesDyn::from(strides),
                offset_bounds: None,
            });
        }
        compute_reshape_strides(
            self.shape.as_slice(),
            self.strides.as_slice(),
            target.as_slice(),
            &mut strides,
        )?;
        Some(Self {
            shape: target,
            strides: StridesDyn::from(strides),
            offset_bounds: self.offset_bounds,
        })
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;
    use nd_layout::{AxisChunks, ExactChunks, IndexSpace, Layout, Windows};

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
        let Some((min_off, max_off)) = layout.offset_bounds() else {
            return;
        };
        let Some(plan) = layout.exact_chunks_plan(&ShapeN::new([c0, c1])) else {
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
        let Some((min_off, max_off)) = layout.offset_bounds() else {
            return;
        };
        let Some(plan) = layout.lanes_plan(axis) else {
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
        let Some((min_off, max_off)) = layout.offset_bounds() else {
            return;
        };
        let Some(plan) = layout.windows_plan(&ShapeN::new([w0, w1])) else {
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
        let Some((min_off, max_off)) = layout.offset_bounds() else {
            return;
        };
        let Some(plan) = layout.axis_chunks_plan(0, chunk) else {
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
        let bounds = layout.offset_bounds();
        let mut expected = layout.offsets();
        let count = layout.fold_ordered_runs(0_usize, |mut visited, start, len, stride| {
            let mut off = start;
            let mut i = 0;
            while i < len {
                assert_eq!(expected.next(), Some(off));
                if let Some((min_off, max_off)) = bounds {
                    assert!(off >= min_off && off <= max_off);
                }
                visited += 1;
                i += 1;
                if i < len {
                    off += stride;
                }
            }
            visited
        });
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
        let bounds = layout.offset_bounds();
        let expected_sum: isize = layout.offsets().sum();
        let (count, sum) = layout.fold_unordered_runs(
            (0_usize, 0_isize),
            |(mut visited, mut acc), start, len, stride| {
                let mut off = start;
                let mut i = 0;
                while i < len {
                    if let Some((min_off, max_off)) = bounds {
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
    fn axis_uniform_step_matches_index_axis_2d() {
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
        let Some((sub, step)) = layout.axis_uniform_step(axis) else {
            return;
        };
        let idx: usize = kani::any();
        let axis_len = if axis == 0 { d0 } else { d1 };
        kani::assume(idx < axis_len);
        let (indexed, expected_off) = layout.index_axis(axis, idx).expect("valid axis index");
        assert_eq!(sub.shape().as_array()[0], indexed.shape().as_array()[0]);
        assert_eq!(sub.strides().as_array()[0], indexed.strides().as_array()[0]);
        assert_eq!(sub.offset_bounds(), indexed.offset_bounds());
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
        let Some(plan) = layout.axis_windows_plan(axis, win) else {
            return;
        };
        if plan.outer().len() == 0 {
            return;
        }
        let (min_off, max_off) = layout.offset_bounds().expect("non-empty bounds");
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
        let Some((stepped, translation)) = layout.step_axis(axis, step) else {
            return;
        };
        let (min_off, max_off) = layout.offset_bounds().expect("non-empty bounds");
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
