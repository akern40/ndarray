#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt::Debug;

pub trait Rank: Copy + Eq + Debug + Send + Sync {
    const N: Option<usize>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstRank<const N: usize>;

impl<const N: usize> Rank for ConstRank<N> {
    const N: Option<usize> = Some(N);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynRank;

impl Rank for DynRank {
    const N: Option<usize> = None;
}

pub trait Ranked {
    type NDim: Rank;

    #[must_use]
    fn ndim(&self) -> usize;
}

impl<T: Ranked + ?Sized> Ranked for &T {
    type NDim = T::NDim;

    fn ndim(&self) -> usize {
        (**self).ndim()
    }
}

impl<T, const N: usize> Ranked for [T; N] {
    type NDim = ConstRank<N>;

    fn ndim(&self) -> usize {
        N
    }
}

impl<T> Ranked for [T] {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.len()
    }
}

#[cfg(feature = "alloc")]
impl<T> Ranked for Vec<T> {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.len()
    }
}

#[cfg(feature = "alloc")]
impl<T> Ranked for Box<[T]> {
    type NDim = DynRank;

    fn ndim(&self) -> usize {
        self.len()
    }
}
