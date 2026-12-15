#[cfg(feature = "alloc")]
use alloc::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;
use core::mem::MaybeUninit;

use nd_layout::{IndexOwned, Order, Shape, ShapeN};

use crate::{NdIter, TrustedNdIter};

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
        if !expected.eq_shape(iter.shape()) {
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
        if !expected.eq_shape(iter.shape()) {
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
pub(crate) fn try_collect_flat_into_slice<I>(
    iter: I,
    dst: &mut [I::Item],
    order: Order,
) -> Result<(), CollectError>
where
    I: NdIter,
{
    let shape = iter.shape().clone();
    if shape.size() != Some(dst.len()) {
        return Err(CollectError::ShapeMismatch);
    }
    iter.for_each_indexed(|idx, item| {
        if let Some(flat) = shape.flat_offset(I::Shape::index_as_slice(idx), order)
            && let Some(slot) = dst.get_mut(flat)
        {
            *slot = item;
        }
    });
    Ok(())
}

#[inline]
pub(crate) fn try_collect_flat_into_uninit_slice<'a, I>(
    iter: I,
    dst: &'a mut [MaybeUninit<I::Item>],
    order: Order,
) -> Result<&'a mut [I::Item], CollectError>
where
    I: TrustedNdIter,
{
    let shape = iter.shape().clone();
    let len = dst.len();
    if shape.size() != Some(len) {
        return Err(CollectError::ShapeMismatch);
    }
    iter.for_each_indexed(|idx, item| {
        if let Some(flat) = shape.flat_offset(I::Shape::index_as_slice(idx), order)
            && let Some(slot) = dst.get_mut(flat)
        {
            slot.write(item);
        }
    });
    let ptr = dst.as_mut_ptr().cast::<I::Item>();
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
}

#[cfg(feature = "alloc")]
pub(crate) fn collect_flat_from_iter<I, Out>(iter: I, order: Order) -> Out
where
    I: TrustedNdIter,
    Out: FromIterator<I::Item>,
{
    let len = iter.shape().size().unwrap_or(0);
    if len == 0 {
        return core::iter::empty().collect();
    }
    let mut out: Vec<I::Item> = Vec::with_capacity(len);
    let _ = try_collect_flat_into_uninit_slice(iter, out.spare_capacity_mut(), order);
    unsafe {
        out.set_len(len);
    }
    out.into_iter().collect()
}
