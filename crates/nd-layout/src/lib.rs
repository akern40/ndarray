#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

mod axis;
mod axis_values;
#[cfg(feature = "alloc")]
mod axis_values_dyn;
mod index_space;
mod layout;
mod memory_runs;
mod rank;
mod shape;
#[cfg(feature = "alloc")]
mod shape_dyn;
mod strided;
mod strides;
#[cfg(feature = "alloc")]
mod strides_dyn;

pub use axis::{AxisOps, AxisSelection, SplitAxis};
pub use axis_values::AxisValuesN;
#[cfg(feature = "alloc")]
pub use axis_values_dyn::AxisValuesDyn;
pub use index_space::{IndexSpace, RowMajorIndices};
pub use layout::{Layout, LogicalOffsets};
pub use memory_runs::{MemoryRun, MemoryRuns};
pub use rank::{ConstRank, DynRank, Rank, Ranked};
pub use shape::{Shape, ShapeN};
#[cfg(feature = "alloc")]
pub use shape_dyn::ShapeDyn;
pub use strided::{StridedLayout, StridedOffsets};
pub use strides::{Strides, StridesN};
#[cfg(feature = "alloc")]
pub use strides_dyn::StridesDyn;
