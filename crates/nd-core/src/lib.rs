#![no_std]

mod array;
mod iter;
mod lanes;
mod storage;
mod traversal;

pub use array::{ArrayAxis, ArrayBase};
pub use iter::{IndexedIter, OffsetIter};
pub use lanes::{RefLane, RefLanes};
pub use traversal::{PositionalTraversal, RefTraversal};
