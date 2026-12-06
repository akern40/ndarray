#![no_std]

extern crate alloc;

mod array;
mod iter;
mod traversal;

pub use array::ArrayBase;
pub use iter::OffsetIter;
pub use traversal::{FromArray, Map, SliceWriter};
