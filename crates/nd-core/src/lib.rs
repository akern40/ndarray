#![no_std]

extern crate alloc;

mod array;
mod iter;
mod traversal;
mod zip;

pub use array::ArrayBase;
pub use iter::OffsetIter;
pub use traversal::{FromArray, Map, SliceWriter};
pub use zip::{Zip2, Zip2Map, Zip3, Zip3Map};
