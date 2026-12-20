#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

mod affine_plan;
mod axis;
mod axis_values;
#[cfg(feature = "alloc")]
mod axis_values_dyn;
mod broadcast;
mod index_space;
mod indices;
mod lane_layout;
mod layout;
mod order;
mod rank;
mod shape;
#[cfg(feature = "alloc")]
mod shape_dyn;
mod subview_plan;

pub use affine_plan::{
    AffineAxis, AffinePlan, AffinePlanOffsets, AffineTraversal, IntoAffinePlanOffsets,
};
pub use axis::{
    AxisSelection, IndexAxis, InsertAxis, InvertAxis, MergeAxes, ReorderAxes, Reshape, SelectAxis,
    SliceAxis, SplitAt, SplitAxis, SplitLayouts, StepAxis,
};
pub use axis_values::AxisValuesN;
#[cfg(feature = "alloc")]
pub use axis_values_dyn::AxisValuesDyn;
pub use broadcast::{Broadcast, CoBroadcast, CoBroadcastTo};
pub use index_space::{IndexOwned, IndexSpace};
pub use indices::{Indices, IndicesIter, IterInOrder};
pub use lane_layout::{LaneLayout, LaneOffsets, LanePlan};
pub use layout::{DensePlacement, Layout};
pub use order::Order;
pub use rank::{ConstRank, DynRank, Rank, Ranked};
pub use shape::{
    InsertShapeAxis, RemoveShapeAxis, ReorderShape, ResizeAxis, Shape, ShapeN, TryFromAxisLens,
};
#[cfg(feature = "alloc")]
pub use shape_dyn::ShapeDyn;
pub use subview_plan::{
    AxisChunkPlan, AxisChunks, AxisWindows, ExactChunks, Lanes, TilePlan, Windows,
};
