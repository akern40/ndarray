#![no_std]

mod lanes;
mod runs;
mod strided;
mod traversal;

pub use lanes::{
    AffineLane, AffineLaneCursor, AffineLaneIter, AffineLanes, ContiguousLaneIter, ContiguousLanes,
    PositionalLane, PositionalLaneCursor, PositionalLaneIter, PositionalLanes,
};
pub use nd_core::ContiguousRun;
pub use runs::UnitStrideRuns;
pub use strided::{StridedLayout, StridedOffsets};
pub use traversal::{StridedRunIter, StridedRunTraversal};
