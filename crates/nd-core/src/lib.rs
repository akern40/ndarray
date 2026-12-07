#![no_std]

extern crate alloc;

mod array;
mod iter;
mod subview;
mod traversal;

pub use array::{
    Array, ArrayRef, ArrayView, ArrayViewMut, RawArrayParts, validate_cursor_storage_layout,
};
pub use iter::{OffsetIter, OffsetIterMut};
pub use subview::{AxisIter, AxisIterMut, TileIter, TileIterMut};
pub use traversal::{FromArray, Map, SliceWriter};
