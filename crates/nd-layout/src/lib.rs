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

pub use axis::{
    AxisSelection, AxisSlice, InvertAxis, ReorderAxes, SelectAxis, SliceAxis, SplitAxis,
    SplitLayouts,
};
pub use axis_values::AxisValuesN;
#[cfg(feature = "alloc")]
pub use axis_values_dyn::AxisValuesDyn;
pub use index_space::{IndexSpace, RowMajorIndices};
pub use layout::{Layout, Strided};
pub use memory_runs::{MemoryRun, MemoryRuns};
pub use rank::{ConstRank, DynRank, Rank, Ranked};
pub use shape::{Shape, ShapeN, WithAxisLen};
#[cfg(feature = "alloc")]
pub use shape_dyn::ShapeDyn;
pub use strided::{StridedLayout, StridedLayoutN, StridedOffsets};
#[cfg(feature = "alloc")]
pub use strided::{StridedLayoutDyn, StridedOffsetsDyn};
pub use strides::{Strides, StridesN, WithAxisStride};
#[cfg(feature = "alloc")]
pub use strides_dyn::StridesDyn;
