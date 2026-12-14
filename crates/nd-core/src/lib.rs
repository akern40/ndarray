#![no_std]

extern crate alloc;

mod array;
mod iter;
mod subview;
mod traversal;

pub use array::{
    Array, ArrayRef, ArrayView, ArrayViewMut, RawArrayParts, validate_cursor_storage_layout,
};
pub use iter::{Indexed, OffsetIter, OffsetIterMut};
pub use subview::{
    AxisChunksIter, AxisChunksIterMut, AxisIter, AxisIterMut, AxisView, AxisViewMut, TileIter,
    TileIterMut, Tiles, TilesMut, WindowsMut,
};
pub use traversal::{FromArray, Map, SliceWriter, UnordTraversal, UnordTraversalMut};
