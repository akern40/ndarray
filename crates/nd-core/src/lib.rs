#![no_std]

mod array;
mod iter;
mod storage;
mod traversal;
mod view;

pub use array::{ArrayAxis, ArrayBase};
pub use iter::{IndexedIter, OffsetIter};
pub use traversal::{PositionalTraversal, RefTraversal, SliceStridedIter, SliceStridedTraversal};
pub use view::{SliceView, SliceViewAxis, SliceViewMut, SliceViewMutAxis};
