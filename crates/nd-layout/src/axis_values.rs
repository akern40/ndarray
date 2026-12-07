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
    pub const fn as_slice(&self) -> &[T] {
        &self.values
    }

    pub(crate) const fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.values
    }

    #[must_use]
    pub const fn into_array(self) -> [T; N]
    where
        T: Copy,
    {
        self.values
    }

    #[must_use]
    pub fn with_value(mut self, axis: usize, value: T) -> Option<Self> {
        let slot = self.values.get_mut(axis)?;
        *slot = value;
        Some(self)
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

impl<T: Copy, const N: usize> AxisValuesN<T, N> {
    #[must_use]
    pub fn reverse_values(mut self) -> Self {
        self.values.reverse();
        self
    }

    #[must_use]
    pub fn swap_values(mut self, first: usize, second: usize) -> Option<Self> {
        if first >= N || second >= N {
            return None;
        }
        self.values.swap(first, second);
        Some(self)
    }

    #[must_use]
    pub fn permute_values(self, order: &[usize]) -> Option<Self> {
        if order.len() != N {
            return None;
        }
        let mut permuted = self.values;
        if N <= usize::BITS as usize {
            let mut seen = 0_usize;
            for (target, &source) in permuted.iter_mut().zip(order.iter()) {
                let value = *self.values.get(source)?;
                let bit = 1_usize << source;
                if (seen & bit) != 0 {
                    return None;
                }
                seen |= bit;
                *target = value;
            }
            return Some(Self::new(permuted));
        }

        let mut seen = [false; N];
        for (target, &source) in permuted.iter_mut().zip(order.iter()) {
            let value = *self.values.get(source)?;
            let slot = seen.get_mut(source)?;
            if *slot {
                return None;
            }
            *slot = true;
            *target = value;
        }
        Some(Self::new(permuted))
    }
}
