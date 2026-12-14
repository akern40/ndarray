#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::iter::FusedIterator;

use crate::{Order, Shape, ShapeN};
#[cfg(feature = "alloc")]
use crate::{Ranked, ShapeDyn};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Indices<Sh> {
    shape: Sh,
    origin: Sh,
    end: Sh,
}

impl<Sh> Indices<Sh> {
    #[inline]
    #[must_use]
    pub fn new(shape: Sh) -> Self
    where
        Self: From<Sh>,
    {
        Self::from(shape)
    }

    #[inline]
    #[must_use]
    pub const fn shape(&self) -> &Sh {
        &self.shape
    }

    #[inline]
    #[must_use]
    pub const fn origin(&self) -> &Sh {
        &self.origin
    }

    #[inline]
    #[must_use]
    pub const fn end(&self) -> &Sh {
        &self.end
    }
}

pub trait IterInOrder<Sh> {
    fn iter_in(self, order: Order) -> IndicesIter<Sh>;
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IndicesIter<Sh> {
    origin: Sh,
    end: Sh,
    coords: Sh,
    done: bool,
    remaining: Option<usize>,
    order: Order,
}

impl<const N: usize> Indices<ShapeN<N>> {
    #[inline]
    #[must_use]
    pub fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let axis_len = self.shape.axis_len(axis)?;
        if index > axis_len {
            return None;
        }
        let orig_axis = self.origin.axis_len(axis)?;
        let mid_axis = orig_axis.checked_add(index)?;
        let left_shape = self.shape.with_value(axis, index)?;
        let right_shape = self.shape.with_value(axis, axis_len - index)?;
        let left_end = self.end.with_value(axis, mid_axis)?;
        let right_origin = self.origin.with_value(axis, mid_axis)?;
        let left = Self {
            shape: left_shape,
            origin: self.origin,
            end: left_end,
        };
        let right = Self {
            shape: right_shape,
            origin: right_origin,
            end: self.end,
        };
        Some((left, right))
    }
}

impl<const N: usize> From<ShapeN<N>> for Indices<ShapeN<N>> {
    #[inline]
    fn from(shape: ShapeN<N>) -> Self {
        let zero = ShapeN::new([0; N]);
        Self {
            shape,
            origin: zero,
            end: shape,
        }
    }
}

impl<const N: usize> IterInOrder<ShapeN<N>> for Indices<ShapeN<N>> {
    #[inline]
    fn iter_in(self, order: Order) -> IndicesIter<ShapeN<N>> {
        let done = self.shape.as_array().contains(&0);
        let remaining = self.shape.size();
        IndicesIter {
            origin: self.origin,
            end: self.end,
            coords: self.origin,
            done,
            remaining,
            order,
        }
    }
}

impl<const N: usize> Iterator for IndicesIter<ShapeN<N>> {
    type Item = [usize; N];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let out = *self.coords.as_array();
        if let Some(rem) = &mut self.remaining {
            *rem = rem.saturating_sub(1);
        }
        let order = self.order;
        let coords = self.coords.as_mut_slice();
        let end = self.end.as_array();
        let origin = self.origin.as_array();
        let n = coords.len();
        if n > 0 {
            let fast_axis = match order {
                Order::RowMajor => n - 1,
                Order::ColMajor => 0,
            };
            if let (Some(fast_c), Some(&fast_e)) = (coords.get_mut(fast_axis), end.get(fast_axis))
                && *fast_c + 1 < fast_e
            {
                *fast_c += 1;
                return Some(out);
            }
        }
        let mut carried = true;
        for pos in 0..n {
            let axis = match order {
                Order::RowMajor => n - 1 - pos,
                Order::ColMajor => pos,
            };
            let (Some(coord), Some(&orig), Some(&limit)) =
                (coords.get_mut(axis), origin.get(axis), end.get(axis))
            else {
                continue;
            };
            if *coord + 1 < limit {
                *coord += 1;
                carried = false;
                break;
            }
            *coord = orig;
        }
        if carried {
            self.done = true;
        }
        Some(out)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.remaining.map_or((0, None), |rem| (rem, Some(rem)))
    }

    #[inline]
    fn fold<B, F>(mut self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        if self.order == Order::ColMajor {
            for item in self.by_ref() {
                init = f(init, item);
            }
            return init;
        }
        if self.done {
            return init;
        }
        let origin = *self.origin.as_array();
        let end = *self.end.as_array();
        let mut coords = *self.coords.as_array();
        if N == 0 {
            self.done = true;
            return f(init, coords);
        }
        let Some((&last_orig, outer_origin)) = origin.split_last() else {
            return init;
        };
        let Some((&last_end, outer_end)) = end.split_last() else {
            return init;
        };
        loop {
            let mut c = coords.last().copied().unwrap_or(last_end);
            while c < last_end {
                if let Some(slot) = coords.last_mut() {
                    *slot = c;
                }
                init = f(init, coords);
                c += 1;
            }
            if let Some(slot) = coords.last_mut() {
                *slot = last_orig;
            }
            let Some((_, outer_coords)) = coords.split_last_mut() else {
                break;
            };
            let mut carried = true;
            for ((coord, &orig), &limit) in outer_coords
                .iter_mut()
                .zip(outer_origin.iter())
                .zip(outer_end.iter())
                .rev()
            {
                if *coord + 1 < limit {
                    *coord += 1;
                    carried = false;
                    break;
                }
                *coord = orig;
            }
            if carried {
                self.done = true;
                break;
            }
        }
        init
    }
}

impl<const N: usize> FusedIterator for IndicesIter<ShapeN<N>> {}

#[cfg(feature = "alloc")]
impl Indices<ShapeDyn> {
    #[must_use]
    pub fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let axis_len = self.shape.axis_len(axis)?;
        if index > axis_len {
            return None;
        }
        let orig_axis = self.origin.axis_len(axis)?;
        let mid_axis = orig_axis.checked_add(index)?;
        let left_shape = self.shape.clone().with_value(axis, index)?;
        let right_shape = self.shape.with_value(axis, axis_len - index)?;
        let left_end = self.end.clone().with_value(axis, mid_axis)?;
        let right_origin = self.origin.clone().with_value(axis, mid_axis)?;
        let left = Self {
            shape: left_shape,
            origin: self.origin,
            end: left_end,
        };
        let right = Self {
            shape: right_shape,
            origin: right_origin,
            end: self.end,
        };
        Some((left, right))
    }
}

#[cfg(feature = "alloc")]
impl From<ShapeDyn> for Indices<ShapeDyn> {
    fn from(shape: ShapeDyn) -> Self {
        let rank = shape.ndim();
        let origin = ShapeDyn::from(vec![0; rank]);
        let end = shape.clone();
        Self { shape, origin, end }
    }
}

#[cfg(feature = "alloc")]
#[cfg(feature = "alloc")]
impl IterInOrder<ShapeDyn> for Indices<ShapeDyn> {
    fn iter_in(self, order: Order) -> IndicesIter<ShapeDyn> {
        let done = self.shape.as_slice().contains(&0);
        let remaining = self.shape.size();
        let coords = self.origin.clone();
        IndicesIter {
            origin: self.origin,
            end: self.end,
            coords,
            done,
            remaining,
            order,
        }
    }
}

#[cfg(feature = "alloc")]
impl Iterator for IndicesIter<ShapeDyn> {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let out = self.coords.as_slice().to_vec();
        if let Some(rem) = &mut self.remaining {
            *rem = rem.saturating_sub(1);
        }
        let order = self.order;
        let n = self.coords.as_slice().len();
        let mut carried = true;
        for pos in 0..n {
            let axis = match order {
                Order::RowMajor => n - 1 - pos,
                Order::ColMajor => pos,
            };
            let (Some(coord), Some(&orig), Some(&limit)) = (
                self.coords.as_mut_slice().get_mut(axis),
                self.origin.as_slice().get(axis),
                self.end.as_slice().get(axis),
            ) else {
                continue;
            };
            if *coord + 1 < limit {
                *coord += 1;
                carried = false;
                break;
            }
            *coord = orig;
        }
        if carried {
            self.done = true;
        }
        Some(out)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.remaining.map_or((0, None), |rem| (rem, Some(rem)))
    }
}

#[cfg(feature = "alloc")]
impl FusedIterator for IndicesIter<ShapeDyn> {}
