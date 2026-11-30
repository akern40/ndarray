#![no_std]

mod axis;
mod index_space;
mod layout;
mod memory_runs;
mod rank;
mod shape;
mod strided;

pub use axis::{AxisOps, AxisSelection, SplitAxis};
pub use index_space::{IndexSpace, RowMajorIndices};
pub use layout::{Layout, LogicalOffsets};
pub use memory_runs::{MemoryRun, MemoryRuns};
pub use rank::{ConstRank, DynRank, Rank, Ranked};
pub use shape::{Shape, ShapeN};
pub use strided::{StridedLayout, StridedOffsets};
