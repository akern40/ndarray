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
    SliceDenseLanes, SliceFixedLanes,
};
pub use traversal::{PositionalTraversal, RefTraversal, SliceStridedIter, SliceStridedTraversal};
pub use view::{SliceView, SliceViewAxis, SliceViewMut, SliceViewMutAxis};
