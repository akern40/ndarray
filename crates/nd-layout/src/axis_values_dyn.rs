use alloc::boxed::Box;
use alloc::vec;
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

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.values
    }

    #[must_use]
    pub fn into_boxed_slice(self) -> Box<[T]> {
        self.values
    }

    #[must_use]
    pub fn with_value(mut self, axis: usize, value: T) -> Option<Self> {
        let slot = self.values.get_mut(axis)?;
        *slot = value;
        Some(self)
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

impl<T: Clone> AxisValuesDyn<T> {
    #[must_use]
    pub fn reverse_values(mut self) -> Self {
        self.values.reverse();
        self
    }

    #[must_use]
    pub fn swap_values(mut self, first: usize, second: usize) -> Option<Self> {
        let ndim = self.values.len();
        if first >= ndim || second >= ndim {
            return None;
        }
        self.values.swap(first, second);
        Some(self)
    }

    #[must_use]
    pub fn permute_values(self, order: &[usize]) -> Option<Self> {
        let ndim = self.values.len();
        if order.len() != ndim {
            return None;
        }
        if ndim <= usize::BITS as usize {
            let mut seen = 0_usize;
            for &source in order {
                if source >= ndim {
                    return None;
                }
                let bit = 1_usize << source;
                if (seen & bit) != 0 {
                    return None;
                }
                seen |= bit;
            }
        } else {
            let mut seen = vec![false; ndim];
            for &source in order {
                let slot = seen.get_mut(source)?;
                if *slot {
                    return None;
                }
                *slot = true;
            }
        }

        let mut permuted = Vec::with_capacity(ndim);
        for &source in order {
            permuted.push(self.values.get(source)?.clone());
        }
        Some(Self {
            values: permuted.into_boxed_slice(),
        })
    }
}
