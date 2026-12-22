#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::{LanePlan, Layout, Order, Run};

const INLINE_CAP: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineAxis {
    len: usize,
    stride: isize,
}

impl AffineAxis {
    pub const fn new(len: usize, stride: isize) -> Self {
        Self { len, stride }
    }

    pub const fn len(self) -> usize {
        self.len
    }

    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    pub const fn stride(self) -> isize {
        self.stride
    }

    #[inline]
    pub fn span(self) -> Option<isize> {
        let steps = self.len.checked_sub(1)?;
        if steps == 0 || self.stride == 0 {
            return Some(0);
        }
        isize::try_from(steps).ok()?.checked_mul(self.stride)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PlanAxes {
    Inline {
        buf: [AffineAxis; INLINE_CAP],
        len: usize,
    },
    #[cfg(feature = "alloc")]
    Heap(Vec<AffineAxis>),
}

impl PlanAxes {
    fn new(capacity: usize) -> Self {
        #[cfg(feature = "alloc")]
        if capacity > INLINE_CAP {
            return Self::Heap(Vec::with_capacity(capacity));
        }
        let _ = capacity;
        Self::Inline {
            buf: [AffineAxis::new(0, 0); INLINE_CAP],
            len: 0,
        }
    }

    fn push(&mut self, axis: AffineAxis) -> bool {
        match self {
            Self::Inline { buf, len } => {
                if let Some(slot) = buf.get_mut(*len) {
                    *slot = axis;
                    *len += 1;
                    true
                } else {
                    #[cfg(feature = "alloc")]
                    {
                        let mut heap = Vec::with_capacity(INLINE_CAP + 1);
                        if let Some(prefix) = buf.get(..*len) {
                            heap.extend_from_slice(prefix);
                        }
                        heap.push(axis);
                        *self = Self::Heap(heap);
                        true
                    }
                    #[cfg(not(feature = "alloc"))]
                    {
                        false
                    }
                }
            }
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => {
                vec.push(axis);
                true
            }
        }
    }

    fn as_slice(&self) -> &[AffineAxis] {
        match self {
            Self::Inline { buf, len } => buf.get(..*len).unwrap_or(&[]),
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [AffineAxis] {
        match self {
            Self::Inline { buf, len } => buf.get_mut(..*len).unwrap_or(&mut []),
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }

    fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Inline { len, .. } => {
                if new_len < *len {
                    *len = new_len;
                }
            }
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.truncate(new_len),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffinePlan {
    base_offset: isize,
    axes: PlanAxes,
}

impl AffinePlan {
    pub const fn empty() -> Self {
        Self {
            base_offset: 0,
            axes: PlanAxes::Inline {
                buf: [AffineAxis::new(0, 0); INLINE_CAP],
                len: 0,
            },
        }
    }

    pub fn try_from_axes(base_offset: isize, axes: &[AffineAxis]) -> Option<Self> {
        if axes.is_empty() || axes.iter().any(|axis| axis.is_empty()) {
            return Some(Self::empty());
        }
        let mut stored = PlanAxes::new(axes.len());
        for &axis in axes {
            if !stored.push(axis) {
                return None;
            }
        }
        Some(Self {
            base_offset,
            axes: stored,
        })
    }

    pub fn normalize_unordered<I>(logical_axes: I) -> Option<Self>
    where
        I: IntoIterator<Item = AffineAxis>,
    {
        let iter = logical_axes.into_iter();
        let (lower, _) = iter.size_hint();
        let mut raw = PlanAxes::new(lower);

        for axis in iter {
            if axis.is_empty() {
                return Some(Self::empty());
            }
            if axis.len() == 1 {
                continue;
            }
            if !raw.push(axis) {
                return None;
            }
        }

        let mut base_offset = 0isize;
        let mut axes = PlanAxes::new(raw.len());

        for &axis in raw.as_slice() {
            let len = axis.len();
            let stride = axis.stride();
            if stride < 0 {
                let steps = isize::try_from(len - 1).ok()?;
                let shift = steps.checked_mul(stride)?;
                base_offset = base_offset.checked_add(shift)?;
                let pos_stride = stride.checked_neg()?;
                if !axes.push(AffineAxis::new(len, pos_stride)) {
                    return None;
                }
            } else if !axes.push(AffineAxis::new(len, stride)) {
                return None;
            }
        }

        if axes.is_empty() {
            if !axes.push(AffineAxis::new(1, 1)) {
                return None;
            }
            return Some(Self { base_offset, axes });
        }

        axes.as_mut_slice()
            .sort_unstable_by_key(|a| (a.stride == 0, a.stride));
        coalesce_axes(&mut axes);

        Some(Self { base_offset, axes })
    }

    pub fn normalize_ordered<I>(order: Order, logical_axes: I) -> Option<Self>
    where
        I: IntoIterator<Item = AffineAxis>,
    {
        let iter = logical_axes.into_iter();
        let (lower, _) = iter.size_hint();
        let mut axes = PlanAxes::new(lower);

        for axis in iter {
            if axis.is_empty() {
                return Some(Self::empty());
            }
            if axis.len() == 1 {
                continue;
            }
            if !axes.push(axis) {
                return None;
            }
        }

        if axes.is_empty() {
            if !axes.push(AffineAxis::new(1, 1)) {
                return None;
            }
            return Some(Self {
                base_offset: 0,
                axes,
            });
        }

        if order == Order::RowMajor {
            axes.as_mut_slice().reverse();
        }
        coalesce_axes(&mut axes);

        Some(Self {
            base_offset: 0,
            axes,
        })
    }

    pub const fn base_offset(&self) -> isize {
        self.base_offset
    }

    pub fn is_empty(&self) -> bool {
        self.axes.is_empty()
    }

    pub fn ndim(&self) -> usize {
        self.axes.len()
    }

    pub fn inner(&self) -> Option<AffineAxis> {
        self.axes.as_slice().first().copied()
    }

    pub fn outer(&self) -> &[AffineAxis] {
        match self.axes.as_slice().split_first() {
            Some((_, rest)) => rest,
            None => &[],
        }
    }

    pub fn axes(&self) -> &[AffineAxis] {
        self.axes.as_slice()
    }

    pub fn len(&self) -> Option<usize> {
        if self.is_empty() {
            return Some(0);
        }
        self.axes
            .as_slice()
            .iter()
            .try_fold(1_usize, |acc, axis| acc.checked_mul(axis.len))
    }

    pub fn offsets(&self) -> AffinePlanOffsets<'_> {
        AffinePlanOffsets::new(self)
    }

    pub fn into_offsets(self) -> IntoAffinePlanOffsets {
        IntoAffinePlanOffsets::new(self)
    }
    #[inline]
    pub fn fold_runs<B, F>(&self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Run) -> B,
    {
        let Some(inner) = self.inner() else {
            return init;
        };
        let outer = self.outer();
        match outer {
            [] => {
                return f(
                    init,
                    Run {
                        offset: self.base_offset,
                        len: inner.len,
                        stride: inner.stride,
                    },
                );
            }
            &[o0] => {
                let mut acc = init;
                let mut offset = self.base_offset;
                for _ in 0..o0.len {
                    acc = f(
                        acc,
                        Run {
                            offset,
                            len: inner.len,
                            stride: inner.stride,
                        },
                    );
                    offset = offset.wrapping_add(o0.stride);
                }
                return acc;
            }
            &[o0, o1] => {
                let mut acc = init;
                let mut off1 = self.base_offset;
                for _ in 0..o1.len {
                    let mut off0 = off1;
                    for _ in 0..o0.len {
                        acc = f(
                            acc,
                            Run {
                                offset: off0,
                                len: inner.len,
                                stride: inner.stride,
                            },
                        );
                        off0 = off0.wrapping_add(o0.stride);
                    }
                    off1 = off1.wrapping_add(o1.stride);
                }
                return acc;
            }
            _ => {}
        }
        let mut coords = OuterCoords::zeros(outer.len());
        let mut outer_offset = self.base_offset;
        let mut acc = init;
        loop {
            acc = f(
                acc,
                Run {
                    offset: outer_offset,
                    len: inner.len,
                    stride: inner.stride,
                },
            );
            let mut advanced = false;
            for (coord, axis) in coords.as_mut_slice().iter_mut().zip(outer.iter()) {
                let cur = *coord;
                if cur + 1 < axis.len {
                    *coord = cur + 1;
                    outer_offset = outer_offset.wrapping_add(axis.stride);
                    advanced = true;
                    break;
                }
                *coord = 0;
                outer_offset =
                    outer_offset.wrapping_sub(cur.cast_signed().wrapping_mul(axis.stride));
            }
            if !advanced {
                break;
            }
        }
        acc
    }
}

pub unsafe trait AffineTraversal: Layout {
    fn unordered_plan(&self) -> Option<AffinePlan>;
    fn ordered_plan(&self, order: Order) -> Option<AffinePlan>;

    fn lane_plan(&self, _axis: usize) -> Option<LanePlan> {
        None
    }
}

fn coalesce_axes(axes: &mut PlanAxes) {
    let slice = axes.as_mut_slice();
    if slice.len() <= 1 {
        return;
    }

    let mut write = 0usize;
    for read in 1..slice.len() {
        let Some(&prev) = slice.get(write) else {
            break;
        };
        let Some(&next) = slice.get(read) else {
            break;
        };
        let expected = isize::try_from(prev.len)
            .ok()
            .and_then(|n| n.checked_mul(prev.stride));
        if expected == Some(next.stride)
            && let Some(combined_len) = prev.len.checked_mul(next.len)
        {
            if let Some(slot) = slice.get_mut(write) {
                *slot = AffineAxis::new(combined_len, prev.stride);
            }
        } else {
            write += 1;
            if let Some(slot) = slice.get_mut(write) {
                *slot = next;
            }
        }
    }
    axes.truncate(write + 1);
}

#[derive(Clone, Debug)]
enum OuterCoords {
    Inline {
        buf: [usize; INLINE_CAP],
        len: usize,
    },
    #[cfg(feature = "alloc")]
    Heap(Vec<usize>),
}

impl OuterCoords {
    fn zeros(len: usize) -> Self {
        if len <= INLINE_CAP {
            Self::Inline {
                buf: [0; INLINE_CAP],
                len,
            }
        } else {
            #[cfg(feature = "alloc")]
            {
                Self::Heap(vec![0; len])
            }
            #[cfg(not(feature = "alloc"))]
            {
                Self::Inline {
                    buf: [0; INLINE_CAP],
                    len: INLINE_CAP,
                }
            }
        }
    }

    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline { buf, len } => buf.get(..*len).unwrap_or(&[]),
            #[cfg(feature = "alloc")]
            Self::Heap(vec) => vec.as_slice(),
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

#[derive(Clone, Debug)]
pub struct AffinePlanOffsets<'a> {
    plan: &'a AffinePlan,
    outer_coords: OuterCoords,
    outer_offset: isize,
    inner_idx: usize,
    done: bool,
}

impl<'a> AffinePlanOffsets<'a> {
    fn new(plan: &'a AffinePlan) -> Self {
        let done = plan.is_empty();
        Self {
            plan,
            outer_coords: OuterCoords::zeros(plan.outer().len()),
            outer_offset: plan.base_offset(),
            inner_idx: 0,
            done,
        }
    }

    #[inline]
    fn advance_outer(&mut self) -> bool {
        let outer = self.plan.outer();
        let coords = self.outer_coords.as_mut_slice();
        for (coord, axis) in coords.iter_mut().zip(outer.iter()) {
            *coord += 1;
            if *coord < axis.len {
                self.recompute_outer_offset();
                return true;
            }
            *coord = 0;
        }
        false
    }

    #[inline]
    fn recompute_outer_offset(&mut self) {
        let mut offset = self.plan.base_offset();
        for (&coord, axis) in self
            .outer_coords
            .as_slice()
            .iter()
            .zip(self.plan.outer().iter())
        {
            if let Ok(c) = isize::try_from(coord)
                && let Some(delta) = c.checked_mul(axis.stride)
                && let Some(next) = offset.checked_add(delta)
            {
                offset = next;
            }
        }
        self.outer_offset = offset;
    }
}

impl Iterator for AffinePlanOffsets<'_> {
    type Item = isize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let inner = self.plan.inner()?;
        let step = isize::try_from(self.inner_idx).ok()?;
        let offset = self
            .outer_offset
            .checked_add(step.checked_mul(inner.stride)?)?;

        self.inner_idx += 1;
        if self.inner_idx == inner.len {
            self.inner_idx = 0;
            if !self.advance_outer() {
                self.done = true;
            }
        }

        Some(offset)
    }

    fn fold<B, F>(mut self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        if self.done {
            return init;
        }
        let Some(inner) = self.plan.inner() else {
            return init;
        };
        let stride = inner.stride;
        while let Ok(start_step) = isize::try_from(self.inner_idx) {
            let Some(mut offset) = start_step
                .checked_mul(stride)
                .and_then(|d| self.outer_offset.checked_add(d))
            else {
                break;
            };
            let rem = inner.len.saturating_sub(self.inner_idx);
            for i in 0..rem {
                init = f(init, offset);
                if i + 1 < rem {
                    let Some(next) = offset.checked_add(stride) else {
                        return init;
                    };
                    offset = next;
                }
            }
            self.inner_idx = 0;
            if !self.advance_outer() {
                self.done = true;
                break;
            }
        }
        init
    }
}

#[derive(Clone, Debug)]
pub struct IntoAffinePlanOffsets {
    plan: AffinePlan,
    outer_coords: OuterCoords,
    outer_offset: isize,
    inner_idx: usize,
    done: bool,
}

impl IntoAffinePlanOffsets {
    fn new(plan: AffinePlan) -> Self {
        let done = plan.is_empty();
        let outer_len = plan.outer().len();
        let outer_offset = plan.base_offset();
        Self {
            plan,
            outer_coords: OuterCoords::zeros(outer_len),
            outer_offset,
            inner_idx: 0,
            done,
        }
    }

    #[inline]
    fn advance_outer(&mut self) -> bool {
        let outer = self.plan.outer();
        let coords = self.outer_coords.as_mut_slice();
        for (coord, axis) in coords.iter_mut().zip(outer.iter()) {
            *coord += 1;
            if *coord < axis.len {
                self.recompute_outer_offset();
                return true;
            }
            *coord = 0;
        }
        false
    }

    #[inline]
    fn recompute_outer_offset(&mut self) {
        let mut offset = self.plan.base_offset();
        for (&coord, axis) in self
            .outer_coords
            .as_slice()
            .iter()
            .zip(self.plan.outer().iter())
        {
            if let Ok(c) = isize::try_from(coord)
                && let Some(delta) = c.checked_mul(axis.stride)
                && let Some(next) = offset.checked_add(delta)
            {
                offset = next;
            }
        }
        self.outer_offset = offset;
    }

    #[inline]
    pub fn fold_runs<B, F>(mut self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Run) -> B,
    {
        if self.done {
            return init;
        }
        let Some(inner) = self.plan.inner() else {
            return init;
        };
        let stride = inner.stride;
        while let Ok(start_step) = isize::try_from(self.inner_idx) {
            let Some(start) = start_step
                .checked_mul(stride)
                .and_then(|d| self.outer_offset.checked_add(d))
            else {
                break;
            };
            let rem = inner.len.saturating_sub(self.inner_idx);
            if rem > 0 {
                init = f(
                    init,
                    Run {
                        offset: start,
                        len: rem,
                        stride,
                    },
                );
            }
            self.inner_idx = 0;
            if !self.advance_outer() {
                self.done = true;
                break;
            }
        }
        init
    }
}

impl Iterator for IntoAffinePlanOffsets {
    type Item = isize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let inner = self.plan.inner()?;
        let step = isize::try_from(self.inner_idx).ok()?;
        let offset = self
            .outer_offset
            .checked_add(step.checked_mul(inner.stride)?)?;

        self.inner_idx += 1;
        if self.inner_idx == inner.len {
            self.inner_idx = 0;
            if !self.advance_outer() {
                self.done = true;
            }
        }

        Some(offset)
    }

    fn fold<B, F>(mut self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        if self.done {
            return init;
        }
        let Some(inner) = self.plan.inner() else {
            return init;
        };
        let stride = inner.stride;
        while let Ok(start_step) = isize::try_from(self.inner_idx) {
            let Some(mut offset) = start_step
                .checked_mul(stride)
                .and_then(|d| self.outer_offset.checked_add(d))
            else {
                break;
            };
            let rem = inner.len.saturating_sub(self.inner_idx);
            for i in 0..rem {
                init = f(init, offset);
                if i + 1 < rem {
                    let Some(next) = offset.checked_add(stride) else {
                        return init;
                    };
                    offset = next;
                }
            }
            self.inner_idx = 0;
            if !self.advance_outer() {
                self.done = true;
                break;
            }
        }
        init
    }
}
