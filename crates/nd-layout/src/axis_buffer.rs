use core::fmt::Debug;

#[cfg(feature = "alloc")]
use crate::{AxisValuesDyn, DynRank};
use crate::{ConstRank, Rank};

pub trait AxisBuffer<T>: Clone + Debug + Eq + AsRef<[T]> + AsMut<[T]> {
    fn empty_for(capacity: usize) -> Self;

    fn try_filled(value: T, len: usize) -> Option<Self>;

    fn try_push(&mut self, value: T) -> Option<()>;

    fn keep_first(&mut self, len: usize);
}

pub trait AxisBacking: Rank {
    type Buffer<T: Copy + Debug + Default + Eq>: AxisBuffer<T>;
}

#[derive(Clone, Copy, Debug)]
pub struct AxisBufferN<T, const N: usize> {
    values: [T; N],
    len: usize,
}

impl<T: PartialEq, const N: usize> PartialEq for AxisBufferN<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl<T: Eq, const N: usize> Eq for AxisBufferN<T, N> {}

impl<T, const N: usize> AsRef<[T]> for AxisBufferN<T, N> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.values.get(..self.len).unwrap_or(&[])
    }
}

impl<T, const N: usize> AsMut<[T]> for AxisBufferN<T, N> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.values.get_mut(..self.len).unwrap_or(&mut [])
    }
}

impl<T: Copy + Debug + Default + Eq, const N: usize> AxisBuffer<T> for AxisBufferN<T, N> {
    #[inline]
    fn empty_for(_capacity: usize) -> Self {
        Self {
            values: [T::default(); N],
            len: 0,
        }
    }

    #[inline]
    fn try_filled(value: T, len: usize) -> Option<Self> {
        (len <= N).then_some(Self {
            values: [value; N],
            len,
        })
    }

    #[inline]
    fn try_push(&mut self, value: T) -> Option<()> {
        *self.values.get_mut(self.len)? = value;
        self.len += 1;
        Some(())
    }

    #[inline]
    fn keep_first(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

impl<const N: usize> AxisBacking for ConstRank<N> {
    type Buffer<T: Copy + Debug + Default + Eq> = AxisBufferN<T, N>;
}

#[cfg(feature = "alloc")]
impl<T: Copy + Debug + Eq> AxisBuffer<T> for AxisValuesDyn<T> {
    #[inline]
    fn empty_for(capacity: usize) -> Self {
        Self::with_capacity(capacity)
    }

    #[inline]
    fn try_filled(value: T, len: usize) -> Option<Self> {
        Some(Self::from_elem(value, len))
    }

    #[inline]
    fn try_push(&mut self, value: T) -> Option<()> {
        self.push(value);
        Some(())
    }

    #[inline]
    fn keep_first(&mut self, len: usize) {
        self.truncate(len);
    }
}

#[cfg(feature = "alloc")]
impl AxisBacking for DynRank {
    type Buffer<T: Copy + Debug + Default + Eq> = AxisValuesDyn<T>;
}
