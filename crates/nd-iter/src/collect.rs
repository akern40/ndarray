#[cfg(feature = "alloc")]
use alloc::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;
use core::mem::MaybeUninit;

#[cfg(feature = "alloc")]
use nd_layout::{Order, Ranked};
use nd_layout::{Shape, ShapeN};

use crate::{IndexOwned, NdIter, TrustedNdIter};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CollectError {
    ShapeMismatch,
}

impl fmt::Display for CollectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch => f.write_str("destination shape does not match iterator shape"),
        }
    }
}

impl core::error::Error for CollectError {}

#[inline]
#[must_use]
pub fn shapes_equal<A: Shape + ?Sized, B: Shape + ?Sized>(a: &A, b: &B) -> bool {
    let rank = a.ndim();
    if rank != b.ndim() {
        return false;
    }
    for axis in 0..rank {
        if a.axis_len(axis) != b.axis_len(axis) {
            return false;
        }
    }
    true
}

/// An N-dimensional collection constructible from an [`NdIter`] (the N-D analog
/// of `core::iter::FromIterator`).
pub trait FromNdIter<A, Sh: IndexOwned>: Sized {
    fn from_nd_iter<I>(iter: I) -> Self
    where
        I: NdIter<Item = A, Shape = Sh>;
}

/// An already-initialized N-dimensional destination that can be overwritten
/// 1:1 by logical index from an [`NdIter`].
pub trait NdSink<A, Sh: IndexOwned> {
    /// Writes every item from `iter` into `self` at its logical index.
    ///
    /// # Errors
    ///
    /// Returns [`CollectError::ShapeMismatch`] if `self` and `iter` have
    /// different shapes.
    fn try_collect_from<I>(&mut self, iter: I) -> Result<(), CollectError>
    where
        I: NdIter<Item = A, Shape = Sh>;
}

/// An uninitialized N-dimensional destination that can be initialized 1:1 by
/// logical index from a [`TrustedNdIter`].
pub trait NdSinkUninit<A, Sh: IndexOwned>: Sized {
    type Initialized;

    /// Initializes every slot of `self` from `iter` at its logical index.
    ///
    /// # Errors
    ///
    /// Returns [`CollectError::ShapeMismatch`] if `self` and `iter` have
    /// different shapes.
    fn try_collect_from_uninit<I>(self, iter: I) -> Result<Self::Initialized, CollectError>
    where
        I: TrustedNdIter<Item = A, Shape = Sh>;
}

impl<T> NdSink<T, ShapeN<1>> for [T] {
    #[inline]
    fn try_collect_from<I>(&mut self, iter: I) -> Result<(), CollectError>
    where
        I: NdIter<Item = T, Shape = ShapeN<1>>,
    {
        let expected = ShapeN::new([self.len()]);
        if !shapes_equal(&expected, iter.shape()) {
            return Err(CollectError::ShapeMismatch);
        }
        iter.for_each_indexed(|&[idx], item| {
            if let Some(slot) = self.get_mut(idx) {
                *slot = item;
            }
        });
        Ok(())
    }
}

impl<'a, T> NdSinkUninit<T, ShapeN<1>> for &'a mut [MaybeUninit<T>] {
    type Initialized = &'a mut [T];

    #[inline]
    fn try_collect_from_uninit<I>(self, iter: I) -> Result<Self::Initialized, CollectError>
    where
        I: TrustedNdIter<Item = T, Shape = ShapeN<1>>,
    {
        let expected = ShapeN::new([self.len()]);
        if !shapes_equal(&expected, iter.shape()) {
            return Err(CollectError::ShapeMismatch);
        }
        let len = self.len();
        iter.for_each_indexed(|&[idx], item| {
            if let Some(slot) = self.get_mut(idx) {
                slot.write(item);
            }
        });
        let ptr = self.as_mut_ptr().cast::<T>();
        // SAFETY: `iter: TrustedNdIter` guarantees every index in `0..len` was
        // visited and initialized exactly once.
        Ok(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
    }
}

#[cfg(feature = "alloc")]
impl<T> FromNdIter<T, ShapeN<1>> for Vec<T> {
    fn from_nd_iter<I>(iter: I) -> Self
    where
        I: NdIter<Item = T, Shape = ShapeN<1>>,
    {
        let len = iter.shape().axis_len(0).unwrap_or(0);
        let mut out = Self::with_capacity(len);
        // Safe for arbitrary (non-Trusted) NdIter: if indices arrive sequentially
        // or out-of-order, track written slots cleanly without UB.
        let mut slots: Vec<Option<T>> = (0..len).map(|_| None).collect();
        iter.for_each_indexed(|&[idx], item| {
            if let Some(slot) = slots.get_mut(idx) {
                *slot = Some(item);
            }
        });
        for item in slots.into_iter().flatten() {
            out.push(item);
        }
        out
    }
}

#[cfg(feature = "alloc")]
impl<T: Ord, Sh: IndexOwned> FromNdIter<T, Sh> for BTreeSet<T> {
    fn from_nd_iter<I>(iter: I) -> Self
    where
        I: NdIter<Item = T, Shape = Sh>,
    {
        let mut out = Self::new();
        iter.for_each(|item| {
            let _ = out.insert(item);
        });
        out
    }
}

#[cfg(feature = "alloc")]
impl<T, Sh> FromNdIter<T, Sh> for BTreeMap<Sh::OwnedIndex, T>
where
    Sh: IndexOwned,
    Sh::OwnedIndex: Ord,
{
    fn from_nd_iter<I>(iter: I) -> Self
    where
        I: NdIter<Item = T, Shape = Sh>,
    {
        let mut out = Self::new();
        iter.for_each_indexed(|idx, item| {
            drop(out.insert(Sh::own_index(idx), item));
        });
        out
    }
}

#[cfg(feature = "alloc")]
fn fill_flat_strides<Sh: Shape>(shape: &Sh, order: Order, strides: &mut [usize]) {
    let rank = strides.len();
    let mut stride = 1_usize;
    match order {
        Order::RowMajor => {
            for axis in (0..rank).rev() {
                if let Some(slot) = strides.get_mut(axis) {
                    *slot = stride;
                }
                stride = stride.saturating_mul(shape.axis_len(axis).unwrap_or(0));
            }
        }
        Order::ColMajor => {
            for axis in 0..rank {
                if let Some(slot) = strides.get_mut(axis) {
                    *slot = stride;
                }
                stride = stride.saturating_mul(shape.axis_len(axis).unwrap_or(0));
            }
        }
    }
}

#[cfg(feature = "alloc")]
pub(crate) fn collect_flat_vec<I>(iter: I, order: Order) -> Vec<I::Item>
where
    I: TrustedNdIter,
{
    const INLINE_RANK: usize = 12;

    let shape = iter.shape();
    let len = shape.size().unwrap_or(0);
    if len == 0 {
        return Vec::new();
    }
    let rank = shape.ndim();
    let mut inline_strides = [0_usize; INLINE_RANK];
    let mut heap_strides = if rank > INLINE_RANK {
        alloc::vec![0_usize; rank]
    } else {
        Vec::new()
    };
    let strides: &mut [usize] = if rank <= INLINE_RANK {
        inline_strides.get_mut(..rank).unwrap_or(&mut [])
    } else {
        heap_strides.as_mut_slice()
    };
    fill_flat_strides(shape, order, strides);

    let mut out: Vec<I::Item> = Vec::with_capacity(len);
    let spare = out.spare_capacity_mut();
    match strides {
        [] => {
            iter.for_each(|item| {
                if let Some(slot) = spare.first_mut() {
                    slot.write(item);
                }
            });
        }
        &mut [s0] => {
            iter.for_each_indexed(|idx, item| {
                let coords = I::Shape::index_as_slice(idx);
                let flat = coords.first().copied().unwrap_or(0).wrapping_mul(s0);
                if let Some(slot) = spare.get_mut(flat) {
                    slot.write(item);
                }
            });
        }
        &mut [s0, s1] => {
            iter.for_each_indexed(|idx, item| {
                let coords = I::Shape::index_as_slice(idx);
                let flat = coords
                    .first()
                    .copied()
                    .unwrap_or(0)
                    .wrapping_mul(s0)
                    .wrapping_add(coords.get(1).copied().unwrap_or(0).wrapping_mul(s1));
                if let Some(slot) = spare.get_mut(flat) {
                    slot.write(item);
                }
            });
        }
        &mut [s0, s1, s2] => {
            iter.for_each_indexed(|idx, item| {
                let coords = I::Shape::index_as_slice(idx);
                let flat = coords
                    .first()
                    .copied()
                    .unwrap_or(0)
                    .wrapping_mul(s0)
                    .wrapping_add(coords.get(1).copied().unwrap_or(0).wrapping_mul(s1))
                    .wrapping_add(coords.get(2).copied().unwrap_or(0).wrapping_mul(s2));
                if let Some(slot) = spare.get_mut(flat) {
                    slot.write(item);
                }
            });
        }
        strides => {
            iter.for_each_indexed(|idx, item| {
                let mut flat = 0_usize;
                for (&coord, &ax_stride) in I::Shape::index_as_slice(idx).iter().zip(strides.iter())
                {
                    flat = flat.wrapping_add(coord.wrapping_mul(ax_stride));
                }
                if let Some(slot) = spare.get_mut(flat) {
                    slot.write(item);
                }
            });
        }
    }
    // SAFETY: `iter: TrustedNdIter` visited every logical index in `0..shape`
    // exactly once, and contiguous `RowMajor`/`ColMajor` strides form a
    // bijection onto `0..len`.
    unsafe {
        out.set_len(len);
    }
    out
}
