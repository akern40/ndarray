#![no_std]

mod axis;
mod index_space;
mod layout;
mod rank;
mod runs;
mod shape;

pub use axis::{AxisOps, AxisSelection, SplitAxis};
pub use index_space::{IndexSpace, RowMajorIndices};
pub use layout::{Layout, LogicalOffsets};
pub use rank::{ConstRank, DynRank, Rank, Ranked};
pub use runs::{ContiguousRun, UnitStrideRuns, UnorderedRuns};
pub use shape::{Shape, ShapeN};
