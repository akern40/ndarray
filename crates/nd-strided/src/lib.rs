#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

mod memory_runs;
mod strided;
mod strides;
#[cfg(feature = "alloc")]
mod strides_dyn;

pub use memory_runs::{MemoryRun, MemoryRuns};
pub use strided::{Strided, StridedLayout, StridedLayoutN, StridedOffsets};
#[cfg(feature = "alloc")]
pub use strided::{StridedLayoutDyn, StridedOffsetsDyn};
pub use strides::{Strides, StridesN};
#[cfg(feature = "alloc")]
pub use strides_dyn::StridesDyn;
