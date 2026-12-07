#![no_std]

extern crate alloc;

mod array;
mod iter;
mod traversal;

pub use array::{
    Array, ArrayRef, ArrayView, ArrayViewMut, RawArrayParts, validate_cursor_storage_layout,
};
pub use iter::OffsetIter;
pub use traversal::{FromArray, Map, SliceWriter};
