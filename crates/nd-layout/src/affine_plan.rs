use core::iter::FusedIterator;

use crate::{AxisBacking, AxisBuffer, Extent, Order, Run};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AffineAxis {
    len: usize,
    stride: isize,
}

impl AffineAxis {
    pub(crate) const UNIT: Self = Self::new(1, 1);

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

    #[inline]
    pub(crate) const fn nesting_key(self) -> usize {
        self.stride.cast_unsigned().wrapping_sub(1)
    }

    #[inline]
    pub(crate) fn reach_beyond(self, reach: usize) -> Option<usize> {
        if self.len <= 1 {
            return Some(reach);
        }
        let step = self.stride.unsigned_abs();
        (step > reach)
            .then(|| step.checked_mul(self.len - 1))
            .flatten()
            .and_then(|span| span.checked_add(reach))
    }

    #[inline]
    pub(crate) fn merged_with(self, outer: Self) -> Option<Self> {
        let contiguous_stride = isize::try_from(self.len).ok()?.checked_mul(self.stride)?;
        (contiguous_stride == outer.stride)
            .then_some(())
            .and_then(|()| self.len.checked_mul(outer.len))
            .map(|len| Self::new(len, self.stride))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffinePlan<R: AxisBacking> {
    base_offset: isize,
    axes: R::Buffer<AffineAxis>,
    len: Option<usize>,
    extent: Option<Extent>,
}

impl<R: AxisBacking> AffinePlan<R> {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            base_offset: 0,
            axes: R::Buffer::empty_for(0),
            len: Some(0),
            extent: None,
        }
    }

    pub fn try_from_axes(base_offset: isize, axes: &[AffineAxis]) -> Option<Self> {
        if axes.is_empty() || axes.iter().any(|axis| axis.is_empty()) {
            return Some(Self::empty());
        }
        let extent = Extent::of_axes(axes.iter().copied())?.shifted(base_offset)?;
        let mut kept = R::Buffer::empty_for(axes.len());
        for &axis in axes {
            kept.try_push(axis)?;
        }
        let len = axes
            .iter()
            .try_fold(1_usize, |len, axis| len.checked_mul(axis.len));
        Some(Self {
            base_offset,
            axes: kept,
            len,
            extent: Some(extent),
        })
    }

    #[inline]
    pub fn normalize_unordered<I>(logical_axes: I) -> Option<Self>
    where
        I: IntoIterator<Item = AffineAxis>,
    {
        Self::try_normalize_unordered(logical_axes.into_iter().map(Some))
    }

    #[inline]
    pub fn try_normalize_unordered<I>(logical_axes: I) -> Option<Self>
    where
        I: IntoIterator<Item = Option<AffineAxis>>,
    {
        let logical_axes = logical_axes.into_iter();
        let mut sorted = R::Buffer::<AffineAxis>::empty_for(logical_axes.size_hint().0);
        let mut extent = Some(Extent::ORIGIN);
        for axis in logical_axes {
            let axis = axis?;
            if axis.is_empty() {
                return Some(Self::empty());
            }
            if axis.len == 1 {
                continue;
            }
            extent = extent.and_then(|extent| extent.with_axis(axis));
            sorted.try_push(AffineAxis::new(axis.len, axis.stride.wrapping_abs()))?;
            sift_down(sorted.as_mut());
        }
        let extent = extent?;
        let mut len = Some(1_usize);
        let mut kept = 0_usize;
        let slots = sorted.as_mut();
        for read in 0..slots.len() {
            let Some(&axis) = slots.get(read) else {
                break;
            };
            len = len.and_then(|len| len.checked_mul(axis.len));
            if let Some(last) = kept.checked_sub(1).and_then(|last| slots.get_mut(last))
                && let Some(merged) = last.merged_with(axis)
            {
                *last = merged;
                continue;
            }
            if let Some(slot) = slots.get_mut(kept) {
                *slot = axis;
            }
            kept += 1;
        }
        sorted.keep_first(kept);
        Some(Self {
            base_offset: extent.min,
            axes: sorted,
            len,
            extent: Some(extent),
        })
    }

    #[inline]
    pub fn normalize_ordered<I>(order: Order, logical_axes: I) -> Option<Self>
    where
        I: IntoIterator<Item = AffineAxis, IntoIter: DoubleEndedIterator>,
    {
        Self::try_normalize_ordered(order, logical_axes.into_iter().map(Some))
    }

    #[inline]
    pub fn try_normalize_ordered<I>(order: Order, logical_axes: I) -> Option<Self>
    where
        I: IntoIterator<Item = Option<AffineAxis>, IntoIter: DoubleEndedIterator>,
    {
        let logical_axes = logical_axes.into_iter();
        match order {
            Order::RowMajor => Self::from_innermost(logical_axes.rev()),
            Order::ColMajor => Self::from_innermost(logical_axes),
        }
    }

    #[inline]
    fn from_innermost<I>(innermost_first: I) -> Option<Self>
    where
        I: Iterator<Item = Option<AffineAxis>>,
    {
        let mut kept = R::Buffer::<AffineAxis>::empty_for(innermost_first.size_hint().0);
        let mut len = Some(1_usize);
        let mut extent = Some(Extent::ORIGIN);
        for axis in innermost_first {
            let axis = axis?;
            if axis.is_empty() {
                return Some(Self::empty());
            }
            if axis.len == 1 {
                continue;
            }
            extent = extent.and_then(|extent| extent.with_axis(axis));
            len = len.and_then(|len| len.checked_mul(axis.len));
            if let Some(last) = kept.as_mut().last_mut()
                && let Some(merged) = last.merged_with(axis)
            {
                *last = merged;
            } else {
                kept.try_push(axis)?;
            }
        }
        Some(Self {
            base_offset: 0,
            axes: kept,
            len,
            extent: Some(extent?),
        })
    }

    pub const fn base_offset(&self) -> isize {
        self.base_offset
    }

    pub const fn is_empty(&self) -> bool {
        matches!(self.len, Some(0))
    }

    #[inline]
    fn innermost(&self) -> AffineAxis {
        if self.is_empty() {
            return AffineAxis::new(0, 0);
        }
        self.axes
            .as_ref()
            .first()
            .copied()
            .unwrap_or(AffineAxis::UNIT)
    }

    pub const fn extent(&self) -> Option<Extent> {
        self.extent
    }

    #[inline]
    pub fn is_unique(&self) -> bool {
        let mut axes = self.axes.clone();
        axes.as_mut()
            .sort_unstable_by_key(|axis| axis.stride.unsigned_abs());
        axes.as_ref()
            .iter()
            .try_fold(0_usize, |reach, axis| axis.reach_beyond(reach))
            .is_some()
    }

    pub fn contiguous_len(&self) -> Option<usize> {
        let inner = self.innermost();
        let is_contiguous = self.is_empty()
            || (self.base_offset == 0
                && self.outer().is_empty()
                && (inner.stride == 1 || inner.len == 1));
        is_contiguous.then_some(inner.len)
    }

    pub fn ndim(&self) -> usize {
        self.axes().count()
    }

    #[inline]
    pub fn inner(&self) -> Option<AffineAxis> {
        (!self.is_empty()).then(|| self.innermost())
    }

    #[inline]
    pub fn outer(&self) -> &[AffineAxis] {
        self.axes.as_ref().get(1..).unwrap_or_default()
    }

    #[inline]
    pub fn axes(&self) -> impl Iterator<Item = AffineAxis> {
        self.inner().into_iter().chain(self.outer().iter().copied())
    }

    pub const fn len(&self) -> Option<usize> {
        self.len
    }

    #[inline]
    pub fn offsets(&self) -> AffinePlanOffsets<R> {
        self.clone().into_offsets()
    }

    #[inline]
    pub fn into_offsets(self) -> AffinePlanOffsets<R> {
        AffinePlanOffsets::new(self)
    }

    #[inline]
    fn first_run(&self) -> Run {
        let inner = self.innermost();
        Run {
            offset: self.base_offset,
            len: inner.len,
            stride: inner.stride,
        }
    }

    #[inline]
    pub fn fold_runs<B, F>(&self, init: B, f: F) -> B
    where
        F: FnMut(B, Run) -> B,
    {
        if self.is_empty() {
            return init;
        }
        let (nearest, rest) = self
            .outer()
            .split_first()
            .map_or((AffineAxis::UNIT, &[][..]), |(&first, rest)| (first, rest));
        walk_runs::<R, _, _>(self.first_run(), nearest, rest, init, f)
    }
}

#[inline]
fn walk_nearest<B, F>(mut run: Run, nearest: AffineAxis, init: B, f: &mut F) -> B
where
    F: FnMut(B, Run) -> B,
{
    let mut acc = init;
    for _ in 0..nearest.len {
        acc = f(acc, run);
        run.offset = run.offset.wrapping_add(nearest.stride);
    }
    acc
}

#[inline]
pub(crate) fn walk_runs<R, B, F>(
    first: Run,
    nearest: AffineAxis,
    rest: &[AffineAxis],
    init: B,
    mut f: F,
) -> B
where
    R: AxisBacking,
    F: FnMut(B, Run) -> B,
{
    if rest.is_empty() {
        return walk_nearest(first, nearest, init, &mut f);
    }
    let Some(mut steps) = R::Buffer::try_filled(0_usize, rest.len()) else {
        return init;
    };
    let mut acc = init;
    let mut run = first;
    loop {
        acc = walk_nearest(run, nearest, acc, &mut f);
        let Some(next) = advance(rest, steps.as_mut(), run.offset) else {
            return acc;
        };
        run.offset = next;
    }
}

#[inline]
fn sift_down(axes: &mut [AffineAxis]) {
    let mut rest = axes;
    while let [.., before, last] = rest {
        if before.nesting_key() <= last.nesting_key() {
            return;
        }
        core::mem::swap(before, last);
        let kept = rest.len() - 1;
        rest = rest.get_mut(..kept).unwrap_or_default();
    }
}

#[inline]
fn advance(axes: &[AffineAxis], steps: &mut [usize], mut offset: isize) -> Option<isize> {
    for (axis, step) in axes.iter().zip(steps) {
        let taken = *step;
        if taken + 1 < axis.len {
            *step = taken + 1;
            return Some(offset.wrapping_add(axis.stride));
        }
        *step = 0;
        offset = offset.wrapping_sub(taken.cast_signed().wrapping_mul(axis.stride));
    }
    None
}

#[derive(Clone, Debug)]
pub struct AffinePlanOffsets<R: AxisBacking> {
    plan: AffinePlan<R>,
    steps: R::Buffer<usize>,
    outer_offset: isize,
    run: Run,
}

impl<R: AxisBacking> AffinePlanOffsets<R> {
    fn new(plan: AffinePlan<R>) -> Self {
        let run = plan.first_run();
        let (steps, run) = match R::Buffer::try_filled(0_usize, plan.outer().len()) {
            Some(steps) => (steps, run),
            None => (R::Buffer::empty_for(0), Run { len: 0, ..run }),
        };
        Self {
            outer_offset: run.offset,
            plan,
            steps,
            run,
        }
    }

    #[inline]
    fn next_run(&mut self) -> Option<()> {
        if self.plan.is_empty() {
            return None;
        }
        let outer = self.plan.outer();
        self.outer_offset = advance(outer, self.steps.as_mut(), self.outer_offset)?;
        self.run = Run {
            offset: self.outer_offset,
            ..self.plan.first_run()
        };
        Some(())
    }

    #[inline]
    pub fn fold_runs<B, F>(mut self, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Run) -> B,
    {
        loop {
            if self.run.len > 0 {
                init = f(init, self.run);
            }
            if self.next_run().is_none() {
                return init;
            }
        }
    }
}

impl<R: AxisBacking> FusedIterator for AffinePlanOffsets<R> {}

impl<R: AxisBacking> Iterator for AffinePlanOffsets<R> {
    type Item = isize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.run.len == 0 {
            self.next_run()?;
        }
        let offset = self.run.offset;
        self.run.len -= 1;
        self.run.offset = offset.wrapping_add(self.run.stride);
        Some(offset)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self
            .plan
            .outer()
            .iter()
            .zip(self.steps.as_ref())
            .rev()
            .try_fold(0_usize, |runs, (axis, step)| {
                runs.checked_mul(axis.len)?.checked_add(*step)
            })
            .and_then(|visited| {
                let runs = self
                    .plan
                    .outer()
                    .iter()
                    .try_fold(1_usize, |runs, axis| runs.checked_mul(axis.len))?;
                let later = runs.checked_sub(visited)?.checked_sub(1)?;
                later
                    .checked_mul(self.plan.innermost().len)?
                    .checked_add(self.run.len)
            });
        (remaining.unwrap_or(0), remaining)
    }

    fn fold<B, F>(self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        self.fold_runs(init, |mut acc, run| {
            for step in 0..run.len {
                acc = f(acc, run.offset_at(step));
            }
            acc
        })
    }
}
