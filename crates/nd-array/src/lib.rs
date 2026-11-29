#![no_std]

mod lanes;
mod traversal;
mod view;

pub use lanes::{
    SliceDenseLanes, SliceFixedLanes, SliceStridedLane, SliceStridedLaneElementIter,
    SliceStridedLaneIter, SliceStridedLanes,
};
pub use nd_strided_layout::StridedRunTraversal as SliceStridedRunTraversal;
pub use traversal::{SliceStridedIter, SliceStridedTraversal};
pub use view::{
    SliceView, SliceViewAxis, SliceViewExt, SliceViewMut, SliceViewMutAxis, SliceViewMutExt,
};
