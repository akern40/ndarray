use core::{fmt, ops::Deref};

use nd_layout::{IndexSpace, Layout, Shape, SplitAxis, StridedLayout, StridedOffsets};
use nd_storage::{PositionSpace, RefAccess, RefRunAccess, SliceStorage};

pub trait RefLane {
    type Elem;

    type Ref<'a>: Deref<Target = Self::Elem>
    where
        Self: 'a;

    type Iter<'a>: Iterator<Item = Self::Ref<'a>>
    where
        Self: 'a;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get(&self, index: usize) -> Option<Self::Ref<'_>>;

    fn iter(&self) -> Self::Iter<'_>;
}

impl<'data, T> RefLane for &'data [T] {
    type Elem = T;

    type Ref<'a>
        = &'data T
    where
        Self: 'a;

    type Iter<'a>
        = core::slice::Iter<'data, T>
    where
        Self: 'a;

    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    fn get(&self, index: usize) -> Option<Self::Ref<'_>> {
        <[T]>::get(self, index)
    }

    fn iter(&self) -> Self::Iter<'_> {
        <[T]>::iter(self)
    }
}

impl<'data, T, const N: usize> RefLane for &'data [T; N] {
    type Elem = T;

    type Ref<'a>
        = &'data T
    where
        Self: 'a;

    type Iter<'a>
        = core::slice::Iter<'data, T>
    where
        Self: 'a;

    fn len(&self) -> usize {
        N
    }

    fn get(&self, index: usize) -> Option<Self::Ref<'_>> {
        <[T]>::get(self.as_slice(), index)
    }

    fn iter(&self) -> Self::Iter<'_> {
        <[T]>::iter(self.as_slice())
    }
}

pub trait RefLanes<S: RefAccess, L: Layout> {
    type Lane<'a>
    where
        S: 'a,
        L: 'a,
        Self: 'a;

    type Lanes<'a>: Iterator<Item = Self::Lane<'a>>
    where
        S: 'a,
        L: 'a,
        Self: 'a;

    fn lanes<'a>(
        self,
        storage: &'a S,
        layout: &'a L,
        zero_position: &'a S::Position,
    ) -> Option<Self::Lanes<'a>>
    where
        Self: 'a;
}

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

fn scaled_offset(position: usize, stride: isize) -> Option<isize> {
    isize::try_from(position).ok()?.checked_mul(stride)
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

fn positional_lane_get<'a, S: RefAccess>(
    storage: &'a S,
    zero_position: &'a S::Position,
    base_offset: isize,
    stride: isize,
    index: usize,
) -> Option<S::Ref<'a>> {
    let lane_offset = scaled_offset(index, stride)?;
    let offset = base_offset.checked_add(lane_offset)?;
    let position = storage.displace(zero_position, offset)?;
    storage.get(&position)
}

#[derive(Debug, Clone, Copy)]
pub struct PositionalLanes {
    axis: usize,
}

impl PositionalLanes {
    #[must_use]
    pub const fn along(axis: usize) -> Self {
        Self { axis }
    }
}

pub struct PositionalLane<'a, S: RefAccess> {
    storage: &'a S,
    zero_position: &'a S::Position,
    base_offset: isize,
    stride: isize,
    len: usize,
}

impl<S: RefAccess> fmt::Debug for PositionalLane<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PositionalLane").finish_non_exhaustive()
    }
}

impl<'a, S: RefAccess> RefLane for PositionalLane<'a, S> {
    type Elem = S::Elem;

    type Ref<'b>
        = S::Ref<'a>
    where
        Self: 'b;

    type Iter<'b>
        = PositionalLaneCursor<'a, S>
    where
        Self: 'b;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Option<Self::Ref<'_>> {
        if index >= self.len {
            return None;
        }
        positional_lane_get(
            self.storage,
            self.zero_position,
            self.base_offset,
            self.stride,
            index,
        )
    }

    fn iter(&self) -> Self::Iter<'_> {
        PositionalLaneCursor {
            storage: self.storage,
            zero_position: self.zero_position,
            base_offset: self.base_offset,
            stride: self.stride,
            len: self.len,
            next: 0,
        }
    }
}

pub struct PositionalLaneCursor<'a, S: RefAccess> {
    storage: &'a S,
    zero_position: &'a S::Position,
    base_offset: isize,
    stride: isize,
    len: usize,
    next: usize,
}

impl<S: RefAccess> fmt::Debug for PositionalLaneCursor<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PositionalLaneCursor")
            .finish_non_exhaustive()
    }
}

impl<'a, S: RefAccess> Iterator for PositionalLaneCursor<'a, S> {
    type Item = S::Ref<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.len {
            return None;
        }
        let value = positional_lane_get(
            self.storage,
            self.zero_position,
            self.base_offset,
            self.stride,
            self.next,
        )?;
        self.next = self.next.checked_add(1)?;
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.len.saturating_sub(self.next);
        (remaining, Some(remaining))
    }
}

pub struct PositionalLaneIter<'a, S: RefAccess> {
    storage: &'a S,
    zero_position: &'a S::Position,
    geometry: LaneGeometry,
    next_lane: usize,
}

impl<S: RefAccess> fmt::Debug for PositionalLaneIter<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PositionalLaneIter").finish_non_exhaustive()
    }
}

impl<'a, S: RefAccess> Iterator for PositionalLaneIter<'a, S> {
    type Item = PositionalLane<'a, S>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_lane >= self.geometry.count {
            return None;
        }
        let base_offset = scaled_offset(self.next_lane, self.geometry.pitch)?;
        let lane = PositionalLane {
            storage: self.storage,
            zero_position: self.zero_position,
            base_offset,
            stride: self.geometry.stride,
            len: self.geometry.len,
        };
        self.next_lane = self.next_lane.checked_add(1)?;
        Some(lane)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.geometry.count.saturating_sub(self.next_lane);
        (remaining, Some(remaining))
    }
}

impl<S: RefAccess> RefLanes<S, StridedLayout<2>> for PositionalLanes {
    type Lane<'a>
        = PositionalLane<'a, S>
    where
        S: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    type Lanes<'a>
        = PositionalLaneIter<'a, S>
    where
        S: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    fn lanes<'a>(
        self,
        storage: &'a S,
        layout: &'a StridedLayout<2>,
        zero_position: &'a S::Position,
    ) -> Option<Self::Lanes<'a>>
    where
        Self: 'a,
    {
        let geometry = lane_geometry(layout, self.axis)?;
        Some(PositionalLaneIter {
            storage,
            zero_position,
            geometry,
            next_lane: 0,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AffineLanes {
    axis: usize,
}

impl AffineLanes {
    #[must_use]
    pub const fn along(axis: usize) -> Self {
        Self { axis }
    }
}

pub struct AffineLane<'a, S: RefAccess> {
    storage: &'a S,
    zero_position: &'a S::Position,
    base_offset: isize,
    stride: isize,
    len: usize,
}

impl<S: RefAccess> fmt::Debug for AffineLane<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AffineLane").finish_non_exhaustive()
    }
}

impl<'a, S: RefAccess> RefLane for AffineLane<'a, S> {
    type Elem = S::Elem;

    type Ref<'b>
        = S::Ref<'a>
    where
        Self: 'b;

    type Iter<'b>
        = AffineLaneCursor<'a, S>
    where
        Self: 'b;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Option<Self::Ref<'_>> {
        if index >= self.len {
            return None;
        }
        positional_lane_get(
            self.storage,
            self.zero_position,
            self.base_offset,
            self.stride,
            index,
        )
    }

    fn iter(&self) -> Self::Iter<'_> {
        AffineLaneCursor {
            storage: self.storage,
            zero_position: self.zero_position,
            offset: self.base_offset,
            stride: self.stride,
            remaining: self.len,
        }
    }
}

pub struct AffineLaneCursor<'a, S: RefAccess> {
    storage: &'a S,
    zero_position: &'a S::Position,
    offset: isize,
    stride: isize,
    remaining: usize,
}

impl<S: RefAccess> fmt::Debug for AffineLaneCursor<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AffineLaneCursor").finish_non_exhaustive()
    }
}

impl<'a, S: RefAccess> Iterator for AffineLaneCursor<'a, S> {
    type Item = S::Ref<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let storage = self.storage;
        let position = storage.displace(self.zero_position, self.offset)?;
        let value = storage.get(&position)?;
        self.remaining = self.remaining.checked_sub(1)?;
        if self.remaining != 0 {
            self.offset = self.offset.checked_add(self.stride)?;
        }
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

pub struct AffineLaneIter<'a, S: RefAccess> {
    storage: &'a S,
    zero_position: &'a S::Position,
    geometry: LaneGeometry,
    next_lane_offset: Option<isize>,
    remaining_lanes: usize,
}

impl<S: RefAccess> fmt::Debug for AffineLaneIter<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AffineLaneIter").finish_non_exhaustive()
    }
}

impl<'a, S: RefAccess> Iterator for AffineLaneIter<'a, S> {
    type Item = AffineLane<'a, S>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining_lanes == 0 {
            return None;
        }
        let offset = self.next_lane_offset?;
        self.next_lane_offset = offset.checked_add(self.geometry.pitch);
        self.remaining_lanes = self.remaining_lanes.checked_sub(1)?;
        Some(AffineLane {
            storage: self.storage,
            zero_position: self.zero_position,
            base_offset: offset,
            stride: self.geometry.stride,
            len: self.geometry.len,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining_lanes, Some(self.remaining_lanes))
    }
}

impl<S: RefAccess> RefLanes<S, StridedLayout<2>> for AffineLanes {
    type Lane<'a>
        = AffineLane<'a, S>
    where
        S: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    type Lanes<'a>
        = AffineLaneIter<'a, S>
    where
        S: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    fn lanes<'a>(
        self,
        storage: &'a S,
        layout: &'a StridedLayout<2>,
        zero_position: &'a S::Position,
    ) -> Option<Self::Lanes<'a>>
    where
        Self: 'a,
    {
        let geometry = lane_geometry(layout, self.axis)?;
        Some(AffineLaneIter {
            storage,
            zero_position,
            geometry,
            next_lane_offset: Some(0),
            remaining_lanes: geometry.count,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ContiguousLanes {
    axis: usize,
}

impl ContiguousLanes {
    #[must_use]
    pub const fn along(axis: usize) -> Self {
        Self { axis }
    }
}

pub struct ContiguousLaneIter<'a, S: RefRunAccess> {
    storage: &'a S,
    zero_position: &'a S::Position,
    geometry: LaneGeometry,
    next_lane: usize,
}

impl<S: RefRunAccess> fmt::Debug for ContiguousLaneIter<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContiguousLaneIter").finish_non_exhaustive()
    }
}

impl<'a, S: RefRunAccess> Iterator for ContiguousLaneIter<'a, S> {
    type Item = S::Run<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_lane >= self.geometry.count {
            return None;
        }
        let base_offset = scaled_offset(self.next_lane, self.geometry.pitch)?;
        let storage = self.storage;
        let run = if self.geometry.len == 0 {
            storage.run(self.zero_position, 0)?
        } else {
            let position = storage.displace(self.zero_position, base_offset)?;
            storage.run(&position, self.geometry.len)?
        };
        self.next_lane = self.next_lane.checked_add(1)?;
        Some(run)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.geometry.count.saturating_sub(self.next_lane);
        (remaining, Some(remaining))
    }
}

impl<S: RefRunAccess> RefLanes<S, StridedLayout<2>> for ContiguousLanes {
    type Lane<'a>
        = S::Run<'a>
    where
        S: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    type Lanes<'a>
        = ContiguousLaneIter<'a, S>
    where
        S: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    fn lanes<'a>(
        self,
        storage: &'a S,
        layout: &'a StridedLayout<2>,
        zero_position: &'a S::Position,
    ) -> Option<Self::Lanes<'a>>
    where
        Self: 'a,
    {
        let geometry = lane_geometry(layout, self.axis)?;
        if geometry.stride != 1 {
            return None;
        }
        Some(ContiguousLaneIter {
            storage,
            zero_position,
            geometry,
            next_lane: 0,
        })
    }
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
            Self::Positional(lane) => lane.len,
        }
    }

    fn get(&self, index: usize) -> Option<Self::Ref<'_>> {
        match self {
            Self::Contiguous(slice) => slice.get(index),
            Self::Positional(lane) => {
                if index >= lane.len {
                    return None;
                }
                positional_lane_get(
                    lane.storage,
                    lane.zero_position,
                    lane.base_offset,
                    lane.stride,
                    index,
                )
            }
        }
    }

    fn iter(&self) -> Self::Iter<'_> {
        match self {
            Self::Contiguous(slice) => SliceStridedLaneElementIter::Contiguous(slice.iter()),
            Self::Positional(lane) => {
                SliceStridedLaneElementIter::Positional(PositionalLaneCursor {
                    storage: lane.storage,
                    zero_position: lane.zero_position,
                    base_offset: lane.base_offset,
                    stride: lane.stride,
                    len: lane.len,
                    next: 0,
                })
            }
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
            Some(SliceStridedLane::Contiguous(run))
        } else {
            Some(SliceStridedLane::Positional(PositionalLane {
                storage: self.storage,
                zero_position: self.zero_position,
                base_offset,
                stride: self.stride,
                len: self.len,
            }))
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
