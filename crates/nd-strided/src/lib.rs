#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

mod strided;
mod strides;
#[cfg(feature = "alloc")]
mod strides_dyn;

#[cfg(feature = "alloc")]
pub use strided::{IntoStridedOffsetsDyn, StridedLayoutDyn, StridedOffsetsDyn};
pub use strided::{Strided, StridedLayout, StridedLayoutN, StridedOffsets};
pub use strides::{Strides, StridesN};
#[cfg(feature = "alloc")]
pub use strides_dyn::StridesDyn;
