#[cfg(feature = "alloc")]
use alloc::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;
use core::mem::MaybeUninit;

use nd_layout::{DensePlacement, Extent, IndexOwned, IndexSpace, Layout, Shape, ShapeN};

use crate::{NdIter, TrustedNdIter};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CollectError {
    ShapeMismatch,
    InvalidPlacement,
}

impl fmt::Display for CollectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch => f.write_str("destination shape does not match iterator shape"),
            Self::InvalidPlacement => {
                f.write_str("placement layout is incompatible with the destination")
            }
        }
    }
}

impl core::error::Error for CollectError {}

pub trait FromNdIter<A, Sh: IndexOwned>: Sized {
    fn from_nd_iter<I>(iter: I) -> Self
    where
        I: NdIter<Item = A, Shape = Sh>;
}

pub trait NdSink<A, Sh: IndexOwned> {
    fn try_collect_from<I>(&mut self, iter: I) -> Result<(), CollectError>
    where
        I: NdIter<Item = A, Shape = Sh>;
}

pub trait NdSinkUninit<A, Sh: IndexOwned>: Sized {
    type Initialized;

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
        if expected != *iter.shape() {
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
        if expected != *iter.shape() {
            return Err(CollectError::ShapeMismatch);
        }
        let len = self.len();
        iter.for_each_indexed(|&[idx], item| {
            if let Some(slot) = self.get_mut(idx) {
                slot.write(item);
            }
        });
        let ptr = self.as_mut_ptr().cast::<T>();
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

#[inline]
pub(crate) fn try_scatter_into_slice<I, L>(
    iter: I,
    dst: &mut [I::Item],
    placement: &L,
) -> Result<(), CollectError>
where
    I: NdIter,
    L: Layout<Shape = I::Shape, Index = <I::Shape as IndexSpace>::Index>,
{
    if placement.shape() != iter.shape() {
        return Err(CollectError::ShapeMismatch);
    }
    if iter.shape().iter_lens().any(|len| len == 0) {
        return Ok(());
    }
    let valid_placement = placement.is_unique()
        && placement
            .extent()
            .and_then(|Extent { min, max }| {
                let max = usize::try_from(max).ok()?;
                (min >= 0 && max < dst.len()).then_some(())
            })
            .is_some();
    if !valid_placement {
        return Err(CollectError::InvalidPlacement);
    }
    iter.for_each_indexed(|idx, item| {
        if let Some(flat) = placement
            .offset(idx)
            .and_then(|offset| usize::try_from(offset).ok())
            && let Some(slot) = dst.get_mut(flat)
        {
            *slot = item;
        }
    });
    Ok(())
}

#[inline]
pub(crate) fn try_scatter_into_uninit_slice<'a, I, L>(
    iter: I,
    dst: &'a mut [MaybeUninit<I::Item>],
    placement: &DensePlacement<L>,
) -> Result<&'a mut [I::Item], CollectError>
where
    I: TrustedNdIter,
    L: Layout<Shape = I::Shape, Index = <I::Shape as IndexSpace>::Index>,
{
    if placement.shape() != iter.shape() || iter.shape().size() != Some(dst.len()) {
        return Err(CollectError::ShapeMismatch);
    }
    let len = dst.len();
    iter.for_each_indexed(|idx, item| {
        if let Some(flat) = placement
            .offset(idx)
            .and_then(|offset| usize::try_from(offset).ok())
            && let Some(slot) = dst.get_mut(flat)
        {
            slot.write(item);
        }
    });
    let ptr = dst.as_mut_ptr().cast::<I::Item>();
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
}
