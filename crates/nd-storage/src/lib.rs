//! Storage abstractions and implementations.
//!
//! The ndarray library supports more than just heap-allocated
//! dense array storage. The goal is for anyone to be able to
//! provide their own storage backing. This crate provides the
//! traits that the rest of the library relies on to achieve
//! that flexibility.

mod cursor;
mod storage;

pub use cursor::*;
pub use storage::*;
