#![no_std]

mod lanes;
mod runs;
mod strided;

pub use lanes::{
    AffineLane, AffineLaneCursor, AffineLaneIter, AffineLanes, ContiguousLaneIter, ContiguousLanes,
    PositionalLane, PositionalLaneCursor, PositionalLaneIter, PositionalLanes,
};
pub use runs::{ContiguousRun, UnitStrideRuns};
pub use strided::{StridedLayout, StridedOffsets};
