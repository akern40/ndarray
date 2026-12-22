use core::ops::ControlFlow;

use nd_layout::{AffineAxis, AxisBacking, AxisBuffer, Extent, IndexSpace, Order};

use crate::IndexOwned;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct IndexedAxis {
    logical_axis: usize,
    len: usize,
    stride: isize,
    flipped: bool,
}

impl IndexedAxis {
    #[inline]
    const fn initial_coord(self) -> usize {
        if self.flipped { self.len - 1 } else { 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexedPlan<R: AxisBacking> {
    base_offset: isize,
    is_empty: bool,
    axes: R::Buffer<IndexedAxis>,
}

impl<R: AxisBacking> IndexedPlan<R> {
    pub fn extent(&self) -> Option<Extent> {
        if self.is_empty {
            return None;
        }
        let axes = self.axes.as_ref().iter();
        let extent = Extent::of_axes(axes.map(|axis| AffineAxis::new(axis.len, axis.stride)))
            .and_then(|extent| extent.shifted(self.base_offset));
        Some(extent.unwrap_or(Extent::FULL))
    }

    pub fn unordered<Sh, F>(shape: &Sh, mut axis_stride: F) -> Option<Self>
    where
        Sh: IndexOwned<NDim = R>,
        F: FnMut(usize) -> Option<isize>,
    {
        let ndim = shape.ndim();
        let mut axes = R::Buffer::empty_for(ndim);
        let mut base_offset = 0_isize;

        for logical_axis in 0..ndim {
            let len = shape.axis_len(logical_axis)?;
            let stride = axis_stride(logical_axis)?;
            if len == 0 {
                return Some(Self {
                    base_offset: 0,
                    is_empty: true,
                    axes: R::Buffer::empty_for(0),
                });
            }
            if len == 1 {
                continue;
            }
            let (eff_stride, flipped) = if stride < 0 {
                let steps = isize::try_from(len - 1).ok()?;
                let shift = steps.checked_mul(stride)?;
                base_offset = base_offset.checked_add(shift)?;
                (stride.checked_neg()?, true)
            } else {
                (stride, false)
            };
            axes.try_push(IndexedAxis {
                logical_axis,
                len,
                stride: eff_stride,
                flipped,
            })?;
        }

        axes.as_mut()
            .sort_unstable_by_key(|a| (a.stride == 0, a.stride));

        Some(Self {
            base_offset,
            is_empty: false,
            axes,
        })
    }

    pub fn ordered<Sh, F>(shape: &Sh, order: Order, mut axis_stride: F) -> Option<Self>
    where
        Sh: IndexOwned<NDim = R>,
        F: FnMut(usize) -> Option<isize>,
    {
        let ndim = shape.ndim();
        let mut axes = R::Buffer::empty_for(ndim);

        for logical_axis in 0..ndim {
            let len = shape.axis_len(logical_axis)?;
            let stride = axis_stride(logical_axis)?;
            if len == 0 {
                return Some(Self {
                    base_offset: 0,
                    is_empty: true,
                    axes: R::Buffer::empty_for(0),
                });
            }
            if len == 1 {
                continue;
            }
            axes.try_push(IndexedAxis {
                logical_axis,
                len,
                stride,
                flipped: false,
            })?;
        }

        if order == Order::RowMajor {
            axes.as_mut().reverse();
        }

        Some(Self {
            base_offset: 0,
            is_empty: false,
            axes,
        })
    }

    #[inline]
    pub fn try_fold<Sh, B, F>(&self, shape: &Sh, init: B, mut f: F) -> ControlFlow<B, B>
    where
        Sh: IndexOwned,
        F: FnMut(B, &<Sh as IndexSpace>::Index, isize) -> ControlFlow<B, B>,
    {
        if self.is_empty {
            return ControlFlow::Continue(init);
        }

        let mut coords = shape.zero_index();
        let Some((&inner, outer)) = self.axes.as_ref().split_first() else {
            return f(init, Sh::index_ref(&coords), self.base_offset);
        };

        {
            let slice = Sh::index_as_mut_slice(&mut coords);
            if let Some(slot) = slice.get_mut(inner.logical_axis) {
                *slot = inner.initial_coord();
            }
            for axis in outer {
                if let Some(slot) = slice.get_mut(axis.logical_axis) {
                    *slot = axis.initial_coord();
                }
            }
        }

        let mut acc = init;
        if outer.is_empty() {
            return run_inner_loop::<Sh, B, F>(inner, self.base_offset, &mut coords, acc, &mut f);
        }

        let Some(mut outer_steps) = R::Buffer::try_filled(0_usize, outer.len()) else {
            return ControlFlow::Continue(acc);
        };
        let mut outer_offset = self.base_offset;

        loop {
            match run_inner_loop::<Sh, B, F>(inner, outer_offset, &mut coords, acc, &mut f) {
                ControlFlow::Continue(next) => acc = next,
                ControlFlow::Break(done) => return ControlFlow::Break(done),
            }

            if !advance_outer::<Sh>(outer, outer_steps.as_mut(), &mut coords, &mut outer_offset) {
                return ControlFlow::Continue(acc);
            }
        }
    }

    #[inline]
    pub fn fold<Sh, B, F>(&self, shape: &Sh, init: B, mut f: F) -> B
    where
        Sh: IndexOwned,
        F: FnMut(B, &<Sh as IndexSpace>::Index, isize) -> B,
    {
        if self.is_empty {
            return init;
        }

        let mut coords = shape.zero_index();
        let Some((&inner, outer)) = self.axes.as_ref().split_first() else {
            return f(init, Sh::index_ref(&coords), self.base_offset);
        };

        {
            let slice = Sh::index_as_mut_slice(&mut coords);
            if let Some(slot) = slice.get_mut(inner.logical_axis) {
                *slot = inner.initial_coord();
            }
            for axis in outer {
                if let Some(slot) = slice.get_mut(axis.logical_axis) {
                    *slot = axis.initial_coord();
                }
            }
        }

        let mut acc = init;
        if outer.is_empty() {
            return fold_inner_loop::<Sh, B, F>(inner, self.base_offset, &mut coords, acc, &mut f);
        }

        let Some(mut outer_steps) = R::Buffer::try_filled(0_usize, outer.len()) else {
            return acc;
        };
        let mut outer_offset = self.base_offset;

        loop {
            acc = fold_inner_loop::<Sh, B, F>(inner, outer_offset, &mut coords, acc, &mut f);

            if !advance_outer::<Sh>(outer, outer_steps.as_mut(), &mut coords, &mut outer_offset) {
                return acc;
            }
        }
    }
}

#[inline]
fn fold_inner_loop<Sh, B, F>(
    inner: IndexedAxis,
    base_offset: isize,
    coords: &mut Sh::OwnedIndex,
    mut acc: B,
    f: &mut F,
) -> B
where
    Sh: IndexOwned,
    F: FnMut(B, &<Sh as IndexSpace>::Index, isize) -> B,
{
    let axis = inner.logical_axis;
    let init_coord = inner.initial_coord();
    let has_slot = axis < Sh::index_as_mut_slice(coords).len();

    if !inner.flipped && inner.stride == 1 {
        if has_slot {
            for step in 0..inner.len {
                if let Some(slot) = Sh::index_as_mut_slice(coords).get_mut(axis) {
                    *slot = step;
                }
                let offset = base_offset.wrapping_add(step.cast_signed());
                acc = f(acc, Sh::index_ref(coords), offset);
            }
        } else {
            for step in 0..inner.len {
                let offset = base_offset.wrapping_add(step.cast_signed());
                acc = f(acc, Sh::index_ref(coords), offset);
            }
        }
        return acc;
    }

    let mut offset = base_offset;
    if inner.flipped {
        for step in 0..inner.len {
            if let Some(slot) = Sh::index_as_mut_slice(coords).get_mut(axis) {
                *slot = init_coord - step;
            }
            acc = f(acc, Sh::index_ref(coords), offset);
            offset = offset.wrapping_add(inner.stride);
        }
    } else {
        for step in 0..inner.len {
            if let Some(slot) = Sh::index_as_mut_slice(coords).get_mut(axis) {
                *slot = step;
            }
            acc = f(acc, Sh::index_ref(coords), offset);
            offset = offset.wrapping_add(inner.stride);
        }
    }
    acc
}

#[inline]
fn run_inner_loop<Sh, B, F>(
    inner: IndexedAxis,
    base_offset: isize,
    coords: &mut Sh::OwnedIndex,
    mut acc: B,
    f: &mut F,
) -> ControlFlow<B, B>
where
    Sh: IndexOwned,
    F: FnMut(B, &<Sh as IndexSpace>::Index, isize) -> ControlFlow<B, B>,
{
    let mut offset = base_offset;
    let init_coord = inner.initial_coord();
    if let Some(slot) = Sh::index_as_mut_slice(coords).get_mut(inner.logical_axis) {
        *slot = init_coord;
    }

    if inner.flipped {
        for step in 0..inner.len {
            if let Some(slot) = Sh::index_as_mut_slice(coords).get_mut(inner.logical_axis) {
                *slot = init_coord - step;
            }
            match f(acc, Sh::index_ref(coords), offset) {
                ControlFlow::Continue(next) => acc = next,
                ControlFlow::Break(done) => return ControlFlow::Break(done),
            }
            offset = offset.wrapping_add(inner.stride);
        }
    } else {
        for step in 0..inner.len {
            if let Some(slot) = Sh::index_as_mut_slice(coords).get_mut(inner.logical_axis) {
                *slot = step;
            }
            match f(acc, Sh::index_ref(coords), offset) {
                ControlFlow::Continue(next) => acc = next,
                ControlFlow::Break(done) => return ControlFlow::Break(done),
            }
            offset = offset.wrapping_add(inner.stride);
        }
    }

    ControlFlow::Continue(acc)
}

#[inline]
fn advance_outer<Sh: IndexOwned>(
    outer: &[IndexedAxis],
    steps: &mut [usize],
    coords: &mut Sh::OwnedIndex,
    outer_offset: &mut isize,
) -> bool {
    let coord_slice = Sh::index_as_mut_slice(coords);
    for (axis, step) in outer.iter().zip(steps.iter_mut()) {
        let cur = *step;
        if cur + 1 < axis.len {
            let next = cur + 1;
            *step = next;
            if let Some(slot) = coord_slice.get_mut(axis.logical_axis) {
                *slot = if axis.flipped {
                    (axis.len - 1) - next
                } else {
                    next
                };
            }
            *outer_offset = outer_offset.wrapping_add(axis.stride);
            return true;
        }
        *step = 0;
        if let Some(slot) = coord_slice.get_mut(axis.logical_axis) {
            *slot = axis.initial_coord();
        }
        let reset = cur.cast_signed().wrapping_mul(axis.stride);
        *outer_offset = outer_offset.wrapping_sub(reset);
    }
    false
}
