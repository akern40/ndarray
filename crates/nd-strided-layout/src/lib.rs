#![no_std]

mod lanes;
mod strided;

pub use lanes::{
    AffineLane, AffineLaneCursor, AffineLaneIter, AffineLanes, ContiguousLaneIter, ContiguousLanes,
    PositionalLane, PositionalLaneCursor, PositionalLaneIter, PositionalLanes,
};
pub use strided::{StridedLayout, StridedOffsets};
