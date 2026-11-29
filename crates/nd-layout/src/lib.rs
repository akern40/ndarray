#![no_std]

mod axis;
mod blocked;
mod index_space;
mod layout;
mod rank;
mod runs;
mod shape;
mod strided;

pub use axis::{AxisOps, AxisSelection, SplitAxis};
pub use blocked::BlockedLayout;
pub use index_space::{IndexSpace, RowMajorIndices};
pub use layout::{Layout, LogicalOffsets};
pub use rank::{ConstRank, DynRank, Rank, Ranked};
pub use runs::{ContiguousRun, UnitStrideRuns};
pub use shape::{Shape, ShapeN};
pub use strided::{StridedLayout, StridedOffsets};
