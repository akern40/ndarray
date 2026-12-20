#![no_std]

extern crate alloc;

mod array;
mod iter;
mod nd_iter;
mod subview;
mod traversal;

pub use array::{
    Array, ArrayRef, ArrayView, ArrayViewMut, CoBroadcastViews, CoBroadcastViewsTo, RawArrayParts,
    validate_cursor_storage_layout,
};
pub use iter::{Indexed, OffsetIter, OffsetIterMut};
pub use nd_iter::{
    ArrayIntoIter, ArrayIntoIterMut, ArrayOrdIter, ArrayOrdIterMut, ArrayUnordIter,
    ArrayUnordIterMut, PlannedLayout, PlannedTiles, PlannedTilesIntoIter, PlannedTilesIntoIterMut,
    PlannedTilesMut, PlannedTilesOrdIter, PlannedTilesOrdIterMut, PlannedTilesUnordIter,
    PlannedTilesUnordIterMut, TilesOrdIter, TilesOrdIterMut, TilesUnordIter, TilesUnordIterMut,
};
pub use subview::{
    AxisChunksIter, AxisChunksIterMut, AxisIter, AxisIterMut, AxisView, AxisViewMut, TileIter,
    TileIterMut, Tiles, TilesMut, WindowsMut,
};
pub use traversal::{FromArray, SliceWriter};
