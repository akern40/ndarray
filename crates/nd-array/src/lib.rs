#![no_std]

mod lanes;
mod traversal;
mod view;

pub use lanes::{
    SliceDenseLanes, SliceFixedLanes, SliceStridedLane, SliceStridedLaneElementIter,
    SliceStridedLaneIter, SliceStridedLanes,
};
pub use traversal::{
    SliceStridedIter, SliceStridedRunIter, SliceStridedRunTraversal, SliceStridedTraversal,
};
pub use view::{
    SliceView, SliceViewAxis, SliceViewExt, SliceViewMut, SliceViewMutAxis, SliceViewMutExt,
};
