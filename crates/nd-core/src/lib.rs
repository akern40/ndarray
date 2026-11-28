#![no_std]

mod array;
mod iter;
mod storage;
mod view;

pub use array::{ArrayAxis, ArrayBase};
pub use iter::{IndexIter, IndexedIter, OffsetIter};
pub use view::{SliceView, SliceViewAxis, SliceViewMut, SliceViewMutAxis};
