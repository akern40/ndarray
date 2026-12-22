//! Axis-length geometry and structural shape transformations.

#[cfg(feature = "alloc")]
mod shape_dyn;
mod shape_n;
mod traits;

#[cfg(feature = "alloc")]
pub use shape_dyn::ShapeDyn;
pub use shape_n::ShapeN;
pub use traits::{InsertShapeAxis, RemoveShapeAxis, ReorderShape, ResizeAxis, Shape};
