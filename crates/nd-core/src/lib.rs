#![no_std]

mod array;
mod iter;
mod strided_iter;

pub use array::ArrayBase;
pub use iter::OffsetIter;
pub use strided_iter::StridedIter;
