use core::fmt;

use nd_core::{RefLane, RefLanes};
use nd_layout::{IndexSpace, Layout, Shape, SplitAxis};
use nd_slice_storage::SliceStorage;
use nd_storage::{PositionSpace, RefRunAccess};
use nd_strided_layout::{PositionalLane, PositionalLaneCursor, StridedLayout, StridedOffsets};

#[derive(Debug, Clone, Copy)]
struct LaneGeometry {
    len: usize,
    count: usize,
    stride: isize,
    pitch: isize,
}

fn lane_geometry(layout: &StridedLayout<2>, axis: usize) -> Option<LaneGeometry> {
    if axis >= 2 {
        return None;
    }
    let other = usize::from(axis == 0);
    let (origins, body) = (*layout).split_axis(axis)?;

    let len = body.shape().as_array().get(axis).copied()?;
    let stride = body.strides().get(axis).copied()?;
    let count = origins.shape().as_array().get(other).copied()?;
    let pitch = origins.strides().get(other).copied()?;

    Some(LaneGeometry {
        len,
        count,
        stride,
        pitch,
    })
}

fn has_dense_logical_lanes<const N: usize>(
    shape: &[usize; N],
    strides: &[isize; N],
    axis: usize,
) -> Option<bool> {
    let lane_len = shape.get(axis).copied()?;
    if strides.get(axis).copied()? != 1 || lane_len == 0 {
        return Some(false);
    }
    let mut expected = isize::try_from(lane_len).ok()?;
    for outer_axis in (0..N).rev() {
        if outer_axis == axis {
            continue;
        }
        let outer_len = shape.get(outer_axis).copied()?;
        if outer_len <= 1 {
            continue;
        }
        if strides.get(outer_axis).copied()? != expected {
            return Some(false);
        }
        let outer_len = isize::try_from(outer_len).ok()?;
        expected = expected.checked_mul(outer_len)?;
    }
    Some(true)
}

#[derive(Debug, Clone, Copy)]
pub struct SliceFixedLanes<const K: usize> {
    axis: usize,
}

impl<const K: usize> SliceFixedLanes<K> {
    #[must_use]
    pub const fn along(axis: usize) -> Self {
        Self { axis }
    }
}

impl<'data, T, const K: usize> RefLanes<SliceStorage<'data, T>, StridedLayout<2>>
    for SliceFixedLanes<K>
{
    type Lane<'a>
        = &'data [T; K]
    where
        SliceStorage<'data, T>: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    type Lanes<'a>
        = core::slice::Iter<'data, [T; K]>
    where
        SliceStorage<'data, T>: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    fn lanes<'a>(
        self,
        storage: &'a SliceStorage<'data, T>,
        layout: &'a StridedLayout<2>,
        zero_position: &'a usize,
    ) -> Option<Self::Lanes<'a>>
    where
        Self: 'a,
    {
        if K == 0 {
            return None;
        }
        let geometry = lane_geometry(layout, self.axis)?;
        let width = isize::try_from(K).ok()?;
        if geometry.len != K || geometry.stride != 1 || geometry.pitch != width {
            return None;
        }
        let len = geometry.count.checked_mul(K)?;
        let slice = storage.slice(*zero_position, len)?;
        let (chunks, remainder) = slice.as_chunks::<K>();
        if !remainder.is_empty() {
            return None;
        }
        Some(chunks.iter())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SliceStridedLanes {
    axis: usize,
}

impl SliceStridedLanes {
    #[must_use]
    pub const fn along(axis: usize) -> Self {
        Self { axis }
    }
}

pub enum SliceStridedLane<'a, 'data, T> {
    Contiguous(&'data [T]),
    Positional(PositionalLane<'a, SliceStorage<'data, T>>),
}

impl<T> fmt::Debug for SliceStridedLane<'_, '_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SliceStridedLane").finish_non_exhaustive()
    }
}

pub enum SliceStridedLaneElementIter<'a, 'data, T> {
    Contiguous(core::slice::Iter<'data, T>),
    Positional(PositionalLaneCursor<'a, SliceStorage<'data, T>>),
}

impl<T> fmt::Debug for SliceStridedLaneElementIter<'_, '_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SliceStridedLaneElementIter")
            .finish_non_exhaustive()
    }
}

impl<'lane, 'data, T> RefLane for SliceStridedLane<'lane, 'data, T>
where
    'data: 'lane,
{
    type Elem = T;

    type Ref<'a>
        = &'data T
    where
        Self: 'a;

    type Iter<'a>
        = SliceStridedLaneElementIter<'lane, 'data, T>
    where
        Self: 'a;

    fn len(&self) -> usize {
        match self {
            Self::Contiguous(slice) => <[T]>::len(slice),
            Self::Positional(lane) => RefLane::len(lane),
        }
    }

    fn get(&self, index: usize) -> Option<Self::Ref<'_>> {
        match self {
            Self::Contiguous(slice) => slice.get(index),
            Self::Positional(lane) => RefLane::get(lane, index),
        }
    }

    fn iter(&self) -> Self::Iter<'_> {
        match self {
            Self::Contiguous(slice) => SliceStridedLaneElementIter::Contiguous(slice.iter()),
            Self::Positional(lane) => SliceStridedLaneElementIter::Positional(RefLane::iter(lane)),
        }
    }
}

impl<'lane, 'data, T> Iterator for SliceStridedLaneElementIter<'lane, 'data, T>
where
    'data: 'lane,
{
    type Item = &'data T;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Contiguous(iter) => iter.next(),
            Self::Positional(iter) => iter.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Contiguous(iter) => iter.size_hint(),
            Self::Positional(iter) => iter.size_hint(),
        }
    }

    fn fold<Acc, G>(self, init: Acc, f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        match self {
            Self::Contiguous(iter) => iter.fold(init, f),
            Self::Positional(iter) => iter.fold(init, f),
        }
    }
}

impl<T> ExactSizeIterator for SliceStridedLaneElementIter<'_, '_, T> {}

pub struct SliceStridedLaneIter<'a, 'data, T, const N: usize> {
    storage: &'a SliceStorage<'data, T>,
    zero_position: &'a usize,
    offsets: StridedOffsets<N>,
    stride: isize,
    len: usize,
    contiguous: bool,
    remaining_lanes: usize,
    dense: Option<core::slice::ChunksExact<'data, T>>,
}

impl<T, const N: usize> fmt::Debug for SliceStridedLaneIter<'_, '_, T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SliceStridedLaneIter")
            .finish_non_exhaustive()
    }
}

impl<'a, 'data, T, const N: usize> Iterator for SliceStridedLaneIter<'a, 'data, T, N>
where
    'data: 'a,
{
    type Item = SliceStridedLane<'a, 'data, T>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(dense) = self.dense.as_mut() {
            let lane = dense.next()?;
            self.remaining_lanes = dense.len();
            return Some(SliceStridedLane::Contiguous(lane));
        }
        let base_offset = self.offsets.next()?;
        self.remaining_lanes = self.remaining_lanes.checked_sub(1)?;
        if self.contiguous {
            let storage = self.storage;
            let run = if self.len == 0 {
                storage.run(self.zero_position, 0)?
            } else {
                let position = storage.displace(self.zero_position, base_offset)?;
                storage.run(&position, self.len)?
            };
            if run.len() != self.len {
                return None;
            }
            Some(SliceStridedLane::Contiguous(run))
        } else {
            Some(SliceStridedLane::Positional(PositionalLane::from_parts(
                self.storage,
                self.zero_position,
                base_offset,
                self.stride,
                self.len,
            )))
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining_lanes, Some(self.remaining_lanes))
    }

    fn fold<Acc, G>(mut self, init: Acc, mut f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        if let Some(dense) = self.dense.take() {
            return dense.fold(init, |accum, slice| {
                f(accum, SliceStridedLane::Contiguous(slice))
            });
        }
        let mut accum = init;
        for lane in self {
            accum = f(accum, lane);
        }
        accum
    }
}

impl<T, const N: usize> ExactSizeIterator for SliceStridedLaneIter<'_, '_, T, N> {}

impl<'data, T, const N: usize> RefLanes<SliceStorage<'data, T>, StridedLayout<N>>
    for SliceStridedLanes
{
    type Lane<'a>
        = SliceStridedLane<'a, 'data, T>
    where
        SliceStorage<'data, T>: 'a,
        StridedLayout<N>: 'a,
        Self: 'a,
        'data: 'a;

    type Lanes<'a>
        = SliceStridedLaneIter<'a, 'data, T, N>
    where
        SliceStorage<'data, T>: 'a,
        StridedLayout<N>: 'a,
        Self: 'a,
        'data: 'a;

    fn lanes<'a>(
        self,
        storage: &'a SliceStorage<'data, T>,
        layout: &'a StridedLayout<N>,
        zero_position: &'a usize,
    ) -> Option<Self::Lanes<'a>>
    where
        Self: 'a,
    {
        let shape = layout.shape().as_array();
        let len = shape.get(self.axis).copied()?;
        let stride = layout.strides().get(self.axis).copied()?;
        let (origins, _) = (*layout).split_axis(self.axis)?;
        let remaining_lanes = origins.shape().size()?;
        let dense = if has_dense_logical_lanes(shape, layout.strides(), self.axis)? {
            let total_len = remaining_lanes.checked_mul(len)?;
            storage
                .slice(*zero_position, total_len)
                .map(|slice| slice.chunks_exact(len))
        } else {
            None
        };
        Some(SliceStridedLaneIter {
            storage,
            zero_position,
            offsets: origins.offsets(),
            stride,
            len,
            contiguous: len <= 1 || stride == 1,
            remaining_lanes,
            dense,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SliceDenseLanes {
    axis: usize,
}

impl SliceDenseLanes {
    #[must_use]
    pub const fn along(axis: usize) -> Self {
        Self { axis }
    }
}

impl<'data, T> RefLanes<SliceStorage<'data, T>, StridedLayout<2>> for SliceDenseLanes {
    type Lane<'a>
        = &'data [T]
    where
        SliceStorage<'data, T>: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    type Lanes<'a>
        = core::slice::ChunksExact<'data, T>
    where
        SliceStorage<'data, T>: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    fn lanes<'a>(
        self,
        storage: &'a SliceStorage<'data, T>,
        layout: &'a StridedLayout<2>,
        zero_position: &'a usize,
    ) -> Option<Self::Lanes<'a>>
    where
        Self: 'a,
    {
        let geometry = lane_geometry(layout, self.axis)?;
        if geometry.len == 0 || geometry.stride != 1 {
            return None;
        }
        let width = isize::try_from(geometry.len).ok()?;
        if geometry.pitch != width {
            return None;
        }
        let len = geometry.count.checked_mul(geometry.len)?;
        let slice = storage.slice(*zero_position, len)?;
        Some(slice.chunks_exact(geometry.len))
    }
}
