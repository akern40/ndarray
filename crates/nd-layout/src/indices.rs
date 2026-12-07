#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::iter::FusedIterator;

#[cfg(feature = "alloc")]
use crate::{Ranked, ShapeDyn};
use crate::{Shape, ShapeN};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Indices<Sh> {
    shape: Sh,
    origin: Sh,
    end: Sh,
    coords: Sh,
    started: bool,
    done: bool,
    remaining: Option<usize>,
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
    pub const fn is_started(&self) -> bool {
        self.started
    }
}

impl<const N: usize> Indices<ShapeN<N>> {
    #[inline]
    #[must_use]
    pub fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        if self.started {
            return None;
        }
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
            done: left_shape.as_array().contains(&0),
            remaining: left_shape.size(),
            shape: left_shape,
            origin: self.origin,
            end: left_end,
            coords: self.origin,
            started: false,
        };
        let right = Self {
            done: right_shape.as_array().contains(&0),
            remaining: right_shape.size(),
            shape: right_shape,
            origin: right_origin,
            end: self.end,
            coords: right_origin,
            started: false,
        };
        Some((left, right))
    }
}

impl<const N: usize> From<ShapeN<N>> for Indices<ShapeN<N>> {
    #[inline]
    fn from(shape: ShapeN<N>) -> Self {
        let done = shape.as_array().contains(&0);
        let remaining = shape.size();
        let zero = ShapeN::new([0; N]);
        Self {
            shape,
            origin: zero,
            end: shape,
            coords: zero,
            started: false,
            done,
            remaining,
        }
    }
}

impl<const N: usize> Iterator for Indices<ShapeN<N>> {
    type Item = [usize; N];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        self.started = true;
        let out = *self.coords.as_array();
        if let Some(rem) = &mut self.remaining {
            *rem = rem.saturating_sub(1);
        }
        let coords = self.coords.as_mut_slice();
        let end = self.end.as_array();
        if let (Some(last_c), Some(&last_e)) = (coords.last_mut(), end.last())
            && *last_c + 1 < last_e
        {
            *last_c += 1;
            return Some(out);
        }
        let mut carried = true;
        for ((coord, &orig), &limit) in coords
            .iter_mut()
            .zip(self.origin.as_array().iter())
            .zip(end.iter())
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

impl<const N: usize> FusedIterator for Indices<ShapeN<N>> {}

#[cfg(feature = "alloc")]
impl Indices<ShapeDyn> {
    #[must_use]
    pub fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        if self.started {
            return None;
        }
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
        let left_coords = self.origin.clone();
        let right_coords = right_origin.clone();
        let left = Self {
            done: left_shape.as_slice().contains(&0),
            remaining: left_shape.size(),
            shape: left_shape,
            origin: self.origin,
            end: left_end,
            coords: left_coords,
            started: false,
        };
        let right = Self {
            done: right_shape.as_slice().contains(&0),
            remaining: right_shape.size(),
            shape: right_shape,
            origin: right_origin,
            end: self.end,
            coords: right_coords,
            started: false,
        };
        Some((left, right))
    }
}

#[cfg(feature = "alloc")]
impl From<ShapeDyn> for Indices<ShapeDyn> {
    fn from(shape: ShapeDyn) -> Self {
        let rank = shape.ndim();
        let done = shape.as_slice().contains(&0);
        let remaining = shape.size();
        let origin = ShapeDyn::from(vec![0; rank]);
        let coords = ShapeDyn::from(vec![0; rank]);
        let end = shape.clone();
        Self {
            shape,
            origin,
            end,
            coords,
            started: false,
            done,
            remaining,
        }
    }
}

#[cfg(feature = "alloc")]
impl Iterator for Indices<ShapeDyn> {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        self.started = true;
        let out = self.coords.as_slice().to_vec();
        if let Some(rem) = &mut self.remaining {
            *rem = rem.saturating_sub(1);
        }
        let mut carried = true;
        for ((coord, &orig), &limit) in self
            .coords
            .as_mut_slice()
            .iter_mut()
            .zip(self.origin.as_slice().iter())
            .zip(self.end.as_slice().iter())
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
        }
        Some(out)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.remaining.map_or((0, None), |rem| (rem, Some(rem)))
    }
}

#[cfg(feature = "alloc")]
impl FusedIterator for Indices<ShapeDyn> {}
