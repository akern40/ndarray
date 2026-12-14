#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;
use core::ops::ControlFlow;

#[cfg(feature = "alloc")]
use nd_layout::ShapeDyn;
use nd_layout::{IndexSpace, Indices, IndicesIter, IterInOrder, Order, ShapeN};

use crate::{IntoNdIter, NdIter, OrderedNdIter, SplitNdIter, TrustedNdIter, debug_shape_field};

#[derive(Clone)]
pub struct IndicesOrd<Sh> {
    indices: Indices<Sh>,
    order: Order,
}

impl<Sh: nd_layout::Shape + fmt::Debug> fmt::Debug for IndicesOrd<Sh> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndicesOrd")
            .field("shape", self.indices.shape())
            .field("order", &self.order)
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
pub struct IndicesUnord<Sh> {
    indices: Indices<Sh>,
}

impl<Sh: nd_layout::Shape + fmt::Debug> fmt::Debug for IndicesUnord<Sh> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        debug_shape_field(f, "IndicesUnord", self.indices.shape())
    }
}

impl<const N: usize> IntoNdIter for Indices<ShapeN<N>> {
    type Item = [usize; N];
    type Shape = ShapeN<N>;
    type Ord = IndicesOrd<ShapeN<N>>;
    type Unord = IndicesUnord<ShapeN<N>>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        IndicesOrd {
            indices: self,
            order,
        }
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        IndicesUnord { indices: self }
    }
}

fn try_fold_indices_n<const N: usize, B, F>(
    indices: Indices<ShapeN<N>>,
    order: Order,
    mut init: B,
    mut f: F,
) -> ControlFlow<B, B>
where
    F: FnMut(B, &[usize; N], [usize; N]) -> ControlFlow<B, B>,
{
    let origin = *indices.origin().as_array();
    for global in indices.iter_in(order) {
        let local = core::array::from_fn(|i| {
            global
                .get(i)
                .copied()
                .unwrap_or(0)
                .wrapping_sub(origin.get(i).copied().unwrap_or(0))
        });
        match f(init, &local, global) {
            ControlFlow::Continue(next) => init = next,
            ControlFlow::Break(done) => return ControlFlow::Break(done),
        }
    }
    ControlFlow::Continue(init)
}

impl<const N: usize> NdIter for IndicesOrd<ShapeN<N>> {
    type Item = [usize; N];
    type Shape = ShapeN<N>;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.indices.shape()
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        try_fold_indices_n(self.indices, self.order, init, f)
    }
}

// SAFETY: `Indices::iter_in` visits every coordinate in `0..shape` exactly once.
unsafe impl<const N: usize> TrustedNdIter for IndicesOrd<ShapeN<N>> {}

impl<const N: usize> SplitNdIter for IndicesOrd<ShapeN<N>> {
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.indices.split_at(axis, index)?;
        Some((
            Self {
                indices: left,
                order: self.order,
            },
            Self {
                indices: right,
                order: self.order,
            },
        ))
    }
}

impl<const N: usize> IntoIterator for IndicesOrd<ShapeN<N>> {
    type Item = [usize; N];
    type IntoIter = IndicesIter<ShapeN<N>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.indices.iter_in(self.order)
    }
}

impl<const N: usize> OrderedNdIter for IndicesOrd<ShapeN<N>> {
    #[inline]
    fn order(&self) -> Order {
        self.order
    }
}

impl<const N: usize> NdIter for IndicesUnord<ShapeN<N>> {
    type Item = [usize; N];
    type Shape = ShapeN<N>;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.indices.shape()
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        try_fold_indices_n(self.indices, Order::RowMajor, init, f)
    }
}

// SAFETY: `Indices::iter_in` visits every coordinate in `0..shape` exactly once.
unsafe impl<const N: usize> TrustedNdIter for IndicesUnord<ShapeN<N>> {}

impl<const N: usize> SplitNdIter for IndicesUnord<ShapeN<N>> {
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.indices.split_at(axis, index)?;
        Some((Self { indices: left }, Self { indices: right }))
    }
}

#[cfg(feature = "alloc")]
impl IntoNdIter for Indices<ShapeDyn> {
    type Item = Vec<usize>;
    type Shape = ShapeDyn;
    type Ord = IndicesOrd<ShapeDyn>;
    type Unord = IndicesUnord<ShapeDyn>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        IndicesOrd {
            indices: self,
            order,
        }
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        IndicesUnord { indices: self }
    }
}

#[cfg(feature = "alloc")]
fn try_fold_indices_dyn<B, F>(
    indices: Indices<ShapeDyn>,
    order: Order,
    mut init: B,
    mut f: F,
) -> ControlFlow<B, B>
where
    F: FnMut(B, &[usize], Vec<usize>) -> ControlFlow<B, B>,
{
    let origin = indices.origin().as_slice().to_vec();
    let mut local = alloc::vec![0_usize; origin.len()];
    for global in indices.iter_in(order) {
        for ((slot, &g), &o) in local.iter_mut().zip(global.iter()).zip(origin.iter()) {
            *slot = g.wrapping_sub(o);
        }
        match f(init, local.as_slice(), global) {
            ControlFlow::Continue(next) => init = next,
            ControlFlow::Break(done) => return ControlFlow::Break(done),
        }
    }
    ControlFlow::Continue(init)
}

#[cfg(feature = "alloc")]
impl NdIter for IndicesOrd<ShapeDyn> {
    type Item = Vec<usize>;
    type Shape = ShapeDyn;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.indices.shape()
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        try_fold_indices_dyn(self.indices, self.order, init, f)
    }
}

#[cfg(feature = "alloc")]
// SAFETY: `Indices::iter_in` visits every coordinate in `0..shape` exactly once.
unsafe impl TrustedNdIter for IndicesOrd<ShapeDyn> {}

#[cfg(feature = "alloc")]
impl SplitNdIter for IndicesOrd<ShapeDyn> {
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.indices.split_at(axis, index)?;
        Some((
            Self {
                indices: left,
                order: self.order,
            },
            Self {
                indices: right,
                order: self.order,
            },
        ))
    }
}

#[cfg(feature = "alloc")]
impl IntoIterator for IndicesOrd<ShapeDyn> {
    type Item = Vec<usize>;
    type IntoIter = IndicesIter<ShapeDyn>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.indices.iter_in(self.order)
    }
}

#[cfg(feature = "alloc")]
impl OrderedNdIter for IndicesOrd<ShapeDyn> {
    #[inline]
    fn order(&self) -> Order {
        self.order
    }
}

#[cfg(feature = "alloc")]
impl NdIter for IndicesUnord<ShapeDyn> {
    type Item = Vec<usize>;
    type Shape = ShapeDyn;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        self.indices.shape()
    }

    #[inline]
    fn try_fold_indexed<B, F>(self, init: B, f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &<Self::Shape as IndexSpace>::Index, Self::Item) -> ControlFlow<B, B>,
    {
        try_fold_indices_dyn(self.indices, Order::RowMajor, init, f)
    }
}

#[cfg(feature = "alloc")]
// SAFETY: `Indices::iter_in` visits every coordinate in `0..shape` exactly once.
unsafe impl TrustedNdIter for IndicesUnord<ShapeDyn> {}

#[cfg(feature = "alloc")]
impl SplitNdIter for IndicesUnord<ShapeDyn> {
    #[inline]
    fn split_at(self, axis: usize, index: usize) -> Option<(Self, Self)> {
        let (left, right) = self.indices.split_at(axis, index)?;
        Some((Self { indices: left }, Self { indices: right }))
    }
}

impl<const N: usize> IntoNdIter for &Indices<ShapeN<N>> {
    type Item = [usize; N];
    type Shape = ShapeN<N>;
    type Ord = IndicesOrd<ShapeN<N>>;
    type Unord = IndicesUnord<ShapeN<N>>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        self.clone().into_iter_ord(order)
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        self.clone().into_iter_unord()
    }
}

#[cfg(feature = "alloc")]
impl IntoNdIter for &Indices<ShapeDyn> {
    type Item = Vec<usize>;
    type Shape = ShapeDyn;
    type Ord = IndicesOrd<ShapeDyn>;
    type Unord = IndicesUnord<ShapeDyn>;

    #[inline]
    fn into_iter_ord(self, order: Order) -> Self::Ord {
        self.clone().into_iter_ord(order)
    }

    #[inline]
    fn into_iter_unord(self) -> Self::Unord {
        self.clone().into_iter_unord()
    }
}
