use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::{AxisValuesN, DynRank, Ranked};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AxisValuesDyn<T> {
    values: Box<[T]>,
}

impl<T> AxisValuesDyn<T> {
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.values
    }

    #[must_use]
    pub fn into_boxed_slice(self) -> Box<[T]> {
        self.values
    }
}

impl<T: Clone> AxisValuesDyn<T> {
    #[must_use]
    pub fn new(values: &[T]) -> Self {
        Self {
            values: values.into(),
        }
    }
}

impl<T: Clone> From<&[T]> for AxisValuesDyn<T> {
    fn from(values: &[T]) -> Self {
        Self::new(values)
    }
}

impl<T, const N: usize> From<[T; N]> for AxisValuesDyn<T> {
    fn from(values: [T; N]) -> Self {
        Self {
            values: Vec::from(values).into_boxed_slice(),
        }
    }
}

impl<T: Clone, const N: usize> From<AxisValuesN<T, N>> for AxisValuesDyn<T> {
    fn from(values: AxisValuesN<T, N>) -> Self {
        Self::new(values.as_slice())
    }
}

impl<T> From<Box<[T]>> for AxisValuesDyn<T> {
    fn from(values: Box<[T]>) -> Self {
        Self { values }
    }
}

impl<T> From<Vec<T>> for AxisValuesDyn<T> {
    fn from(values: Vec<T>) -> Self {
        Self {
            values: values.into_boxed_slice(),
        }
    }
}

impl<T> AsRef<[T]> for AxisValuesDyn<T> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> Ranked for AxisValuesDyn<T> {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.values.len()
    }
}
