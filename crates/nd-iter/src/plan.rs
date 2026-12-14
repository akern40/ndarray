#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::ops::ControlFlow;

use nd_layout::{IndexSpace, Order};

use crate::IndexOwned;

const INLINE_CAP: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexedAxis {
    logical_axis: usize,
    len: usize,
    stride: isize,
    flipped: bool,
}

impl IndexedAxis {
    const ZERO: Self = Self {
        logical_axis: 0,
        len: 0,
        stride: 0,
        flipped: false,
    };

    #[inline]
    const fn initial_coord(self) -> usize {
        if self.flipped { self.len - 1 } else { 0 }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AxisStorage {
    inline: [IndexedAxis; INLINE_CAP],
    len: usize,
    #[cfg(feature = "alloc")]
    heap: Vec<IndexedAxis>,
}

impl AxisStorage {
    fn new(capacity: usize) -> Self {
        #[cfg(feature = "alloc")]
        let heap = if capacity > INLINE_CAP {
            Vec::with_capacity(capacity)
        } else {
            Vec::new()
        };
        let _ = capacity;
        Self {
            inline: [IndexedAxis::ZERO; INLINE_CAP],
            len: 0,
            #[cfg(feature = "alloc")]
            heap,
        }
    }

    fn push(&mut self, axis: IndexedAxis) -> bool {
        #[cfg(feature = "alloc")]
        if !self.heap.is_empty() {
            self.heap.push(axis);
            return true;
        }
        if let Some(slot) = self.inline.get_mut(self.len) {
            *slot = axis;
            self.len += 1;
            true
        } else {
            #[cfg(feature = "alloc")]
            {
                self.heap.reserve(INLINE_CAP + 1);
                if let Some(prefix) = self.inline.get(..self.len) {
                    self.heap.extend_from_slice(prefix);
                }
                self.len = 0;
                self.heap.push(axis);
                true
            }
            #[cfg(not(feature = "alloc"))]
            {
                false
            }
        }
    }

    fn as_slice(&self) -> &[IndexedAxis] {
        #[cfg(feature = "alloc")]
        if !self.heap.is_empty() {
            return self.heap.as_slice();
        }
        self.inline.get(..self.len).unwrap_or(&[])
    }

    fn as_mut_slice(&mut self) -> &mut [IndexedAxis] {
        #[cfg(feature = "alloc")]
        if !self.heap.is_empty() {
            return self.heap.as_mut_slice();
        }
        self.inline.get_mut(..self.len).unwrap_or(&mut [])
    }
}

enum OuterSteps {
    Inline {
        buf: [usize; INLINE_CAP],
        len: usize,
    },
    #[cfg(feature = "alloc")]
    Heap(Vec<usize>),
}

impl OuterSteps {
    fn zeros(len: usize) -> Self {
        #[cfg(feature = "alloc")]
        if len > INLINE_CAP {
            return Self::Heap(alloc::vec![0; len]);
        }
        Self::Inline {
            buf: [0; INLINE_CAP],
            len,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [usize] {
        match self {
            Self::Inline { buf, len } => buf.get_mut(..*len).unwrap_or(&mut []),
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

/// Affine traversal plan that tracks both memory offsets and logical
/// coordinates without coalescing away per-axis indices.
///
/// - [`IndexedPlan::unordered`] flips negative strides so memory is walked
///   forward and sorts axes by ascending stride magnitude (with zero-stride
///   broadcast axes outermost), matching `AffinePlan::normalize_unordered`.
/// - [`IndexedPlan::ordered`] walks axes in exact [`Order::RowMajor`] or
///   [`Order::ColMajor`] sequence while advancing offsets incrementally.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedPlan {
    base_offset: isize,
    is_empty: bool,
    axes: AxisStorage,
}

impl IndexedPlan {
    /// Builds a memory-optimal unordered indexed plan from a shape and per-axis
    /// stride query. Returns `None` if any axis has no affine stride, if stride
    /// arithmetic overflows, or if rank exceeds `INLINE_CAP` without `alloc`.
    #[must_use]
    pub fn unordered<Sh, F>(shape: &Sh, mut axis_stride: F) -> Option<Self>
    where
        Sh: IndexOwned,
        F: FnMut(usize) -> Option<isize>,
    {
        let ndim = shape.ndim();
        let mut axes = AxisStorage::new(ndim);
        let mut base_offset = 0_isize;

        for logical_axis in 0..ndim {
            let len = shape.axis_len(logical_axis)?;
            let stride = axis_stride(logical_axis)?;
            if len == 0 {
                return Some(Self {
                    base_offset: 0,
                    is_empty: true,
                    axes: AxisStorage::new(0),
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
            if !axes.push(IndexedAxis {
                logical_axis,
                len,
                stride: eff_stride,
                flipped,
            }) {
                return None;
            }
        }

        // Innermost axis first: smallest non-zero stride first, zero-stride broadcast axes last.
        axes.as_mut_slice()
            .sort_unstable_by_key(|a| (a.stride == 0, a.stride));

        Some(Self {
            base_offset,
            is_empty: false,
            axes,
        })
    }

    /// Builds an ordered indexed plan in `order` from a shape and per-axis
    /// stride query. Returns `None` if any axis has no affine stride or if rank
    /// exceeds `INLINE_CAP` without `alloc`.
    #[must_use]
    pub fn ordered<Sh, F>(shape: &Sh, order: Order, mut axis_stride: F) -> Option<Self>
    where
        Sh: IndexOwned,
        F: FnMut(usize) -> Option<isize>,
    {
        let ndim = shape.ndim();
        let mut axes = AxisStorage::new(ndim);

        for logical_axis in 0..ndim {
            let len = shape.axis_len(logical_axis)?;
            let stride = axis_stride(logical_axis)?;
            if len == 0 {
                return Some(Self {
                    base_offset: 0,
                    is_empty: true,
                    axes: AxisStorage::new(0),
                });
            }
            if len == 1 {
                continue;
            }
            if !axes.push(IndexedAxis {
                logical_axis,
                len,
                stride,
                flipped: false,
            }) {
                return None;
            }
        }

        // Innermost axis is `axes[0]`: last logical axis for RowMajor, first for ColMajor.
        if order == Order::RowMajor {
            axes.as_mut_slice().reverse();
        }

        Some(Self {
            base_offset: 0,
            is_empty: false,
            axes,
        })
    }

    /// Runs a fallible fold over `(logical_index, offset)` pairs in this plan's
    /// traversal order.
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
        let Some((&inner, outer)) = self.axes.as_slice().split_first() else {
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

        let mut outer_steps = OuterSteps::zeros(outer.len());
        let mut outer_offset = self.base_offset;

        loop {
            match run_inner_loop::<Sh, B, F>(inner, outer_offset, &mut coords, acc, &mut f) {
                ControlFlow::Continue(next) => acc = next,
                ControlFlow::Break(done) => return ControlFlow::Break(done),
            }

            if !advance_outer::<Sh>(
                outer,
                outer_steps.as_mut_slice(),
                &mut coords,
                &mut outer_offset,
            ) {
                return ControlFlow::Continue(acc);
            }
        }
    }

    /// Runs an infallible fold over `(logical_index, offset)` pairs in this
    /// plan's traversal order, avoiding per-element `ControlFlow` branching.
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
        let Some((&inner, outer)) = self.axes.as_slice().split_first() else {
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

        let mut outer_steps = OuterSteps::zeros(outer.len());
        let mut outer_offset = self.base_offset;

        loop {
            acc = fold_inner_loop::<Sh, B, F>(inner, outer_offset, &mut coords, acc, &mut f);

            if !advance_outer::<Sh>(
                outer,
                outer_steps.as_mut_slice(),
                &mut coords,
                &mut outer_offset,
            ) {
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
