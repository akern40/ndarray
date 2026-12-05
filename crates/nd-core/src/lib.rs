#![no_std]

extern crate alloc;

mod array;
mod iter;
mod strided_iter;
mod strided_plan;

pub use array::ArrayBase;
pub use iter::OffsetIter;
pub use strided_iter::StridedIter;
pub use strided_plan::{PlanAxis, StridedPlan, StridedPlanOffsets};
