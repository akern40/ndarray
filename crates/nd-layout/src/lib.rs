#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

mod affine_plan;
mod axis;
mod axis_buffer;
mod axis_range;
mod axis_values;
#[cfg(feature = "alloc")]
mod axis_values_dyn;
mod bounded;
mod extent;
mod in_bounds;
mod index_space;
mod indices;
mod lane_layout;
mod layout;
mod order;
mod rank;
mod shape;
mod subview_plan;
mod traverse;

pub use affine_plan::{AffineAxis, AffinePlan, AffinePlanOffsets};
#[cfg(feature = "alloc")]
pub use axis::ReshapeDyn;
pub use axis::{
    AxisSelection, InBoundsPair, IndexAxis, InsertAxis, InvertAxis, MergeAxes, ReorderAxes,
    Reshape, SelectAxis, SliceAxis, SplitAt, SplitAxis, SplitLayouts, StepAxis,
};
pub use axis_buffer::{AxisBacking, AxisBuffer, AxisBufferN};
pub use axis_range::{AxisPosition, AxisRange};
pub use axis_values::AxisValuesN;
#[cfg(feature = "alloc")]
pub use axis_values_dyn::{AxisValuesDyn, AxisValuesDynIntoIter};
pub use bounded::Bounded;
pub use extent::{Extent, Run};
pub use in_bounds::{InBounds, InBoundsTiles, Translate};
pub use index_space::{IndexOwned, IndexSpace};
pub use indices::{Indices, IndicesIter, IterInOrder};
pub use lane_layout::{LaneLayout, LanePlan};
pub use layout::{DensePlacement, Layout};
pub use order::Order;
pub use rank::{ConstRank, DynRank, Rank, Ranked};
#[cfg(feature = "alloc")]
pub use shape::ShapeDyn;
pub use shape::{InsertShapeAxis, RemoveShapeAxis, ReorderShape, ResizeAxis, Shape, ShapeN};
pub use subview_plan::{
    AxisChunkPlan, AxisChunks, AxisWindows, ExactChunks, Lanes, TilePlan, Windows,
};
pub use traverse::{
    AxisStrides, Offsets, Traverse, fold_disjoint_runs, fold_runs, has_disjoint_strides,
};
