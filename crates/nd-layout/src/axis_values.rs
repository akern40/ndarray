use crate::{ConstRank, Ranked};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisValuesN<T, const N: usize> {
    values: [T; N],
}

impl<T, const N: usize> AxisValuesN<T, N> {
    #[must_use]
    pub const fn new(values: [T; N]) -> Self {
        Self { values }
    }

    #[must_use]
    pub const fn as_array(&self) -> &[T; N] {
        &self.values
    }

    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.values
    }

    #[must_use]
    pub const fn into_array(self) -> [T; N]
    where
        T: Copy,
    {
        self.values
    }
}

impl<T, const N: usize> From<[T; N]> for AxisValuesN<T, N> {
    fn from(values: [T; N]) -> Self {
        Self::new(values)
    }
}

impl<T: Copy, const N: usize> From<AxisValuesN<T, N>> for [T; N] {
    fn from(values: AxisValuesN<T, N>) -> Self {
        values.into_array()
    }
}

impl<T, const N: usize> AsRef<[T]> for AxisValuesN<T, N> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const N: usize> Ranked for AxisValuesN<T, N> {
    type NDim = ConstRank<N>;

    fn ndim(&self) -> usize {
        N
    }
}
