#![no_std]

mod array;
mod iter;
mod lanes;
mod storage;
mod traversal;
mod view;

pub use array::{ArrayAxis, ArrayBase};
pub use iter::{IndexedIter, OffsetIter};
pub use lanes::{
    AffineLane, AffineLaneCursor, AffineLaneIter, AffineLanes, ContiguousLaneIter, ContiguousLanes,
    PositionalLane, PositionalLaneCursor, PositionalLaneIter, PositionalLanes, RefLane, RefLanes,
    SliceDenseLanes, SliceFixedLanes, SliceStridedLane, SliceStridedLaneElementIter,
    SliceStridedLaneIter, SliceStridedLanes,
};
pub use traversal::{
    PositionalTraversal, RefTraversal, SliceStridedIter, SliceStridedRunIter,
    SliceStridedRunTraversal, SliceStridedTraversal,
};
pub use view::{SliceView, SliceViewAxis, SliceViewMut, SliceViewMutAxis};
