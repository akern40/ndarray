use crate::{AxisBacking, AxisBuffer, LanePlan, Layout, Order, Run};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AffineAxis {
    len: usize,
    stride: isize,
}

impl AffineAxis {
    const UNIT: Self = Self::new(1, 1);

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

    fn merged_with(self, outer: Self) -> Option<Self> {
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
    inner: AffineAxis,
    outer: R::Buffer<AffineAxis>,
}

impl<R: AxisBacking> AffinePlan<R> {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            base_offset: 0,
            inner: AffineAxis::new(0, 0),
            outer: R::Buffer::empty_for(0),
        }
    }

    pub fn try_from_axes(base_offset: isize, axes: &[AffineAxis]) -> Option<Self> {
        let Some((&inner, rest)) = axes.split_first() else {
            return Some(Self::empty());
        };
        if axes.iter().any(|axis| axis.is_empty()) {
            return Some(Self::empty());
        }
        let mut outer = R::Buffer::empty_for(rest.len());
        for &axis in rest {
            outer.try_push(axis)?;
        }
        Some(Self {
            base_offset,
            inner,
            outer,
        })
    }

    pub fn normalize_unordered<I>(logical_axes: I) -> Option<Self>
    where
        I: IntoIterator<Item = AffineAxis>,
    {
        let mut axes = collect_extended_axes::<R, I>(logical_axes)?;

        let mut base_offset = 0_isize;
        for axis in axes.as_mut() {
            if axis.stride < 0 {
                base_offset = base_offset.checked_add(axis.span()?)?;
                axis.stride = axis.stride.checked_neg()?;
            }
        }

        axes.as_mut()
            .sort_unstable_by_key(|axis| (axis.stride == 0, axis.stride));
        Some(Self::coalesced(base_offset, axes))
    }

    pub fn normalize_ordered<I>(order: Order, logical_axes: I) -> Option<Self>
    where
        I: IntoIterator<Item = AffineAxis>,
    {
        let mut axes = collect_extended_axes::<R, I>(logical_axes)?;
        if order == Order::RowMajor {
            axes.as_mut().reverse();
        }
        Some(Self::coalesced(0, axes))
    }

    fn coalesced(base_offset: isize, mut axes: R::Buffer<AffineAxis>) -> Self {
        let slice = axes.as_mut();
        let mut inner = None;
        let mut current = slice.first().copied().unwrap_or(AffineAxis::UNIT);
        let mut kept = 0_usize;
        for read in 1..slice.len() {
            let Some(&next) = slice.get(read) else {
                break;
            };
            if let Some(merged) = current.merged_with(next) {
                current = merged;
                continue;
            }
            if inner.is_none() {
                inner = Some(current);
            } else {
                if let Some(slot) = slice.get_mut(kept) {
                    *slot = current;
                }
                kept += 1;
            }
            current = next;
        }
        let inner = if let Some(inner) = inner {
            if let Some(slot) = slice.get_mut(kept) {
                *slot = current;
            }
            kept += 1;
            inner
        } else {
            current
        };
        axes.keep_first(kept);
        Self {
            base_offset,
            inner,
            outer: axes,
        }
    }

    pub const fn base_offset(&self) -> isize {
        self.base_offset
    }

    pub const fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn ndim(&self) -> usize {
        self.axes().count()
    }

    pub fn inner(&self) -> Option<AffineAxis> {
        (!self.is_empty()).then_some(self.inner)
    }

    pub fn outer(&self) -> &[AffineAxis] {
        self.outer.as_ref()
    }

    pub fn axes(&self) -> impl Iterator<Item = AffineAxis> {
        self.inner().into_iter().chain(self.outer().iter().copied())
    }

    pub fn len(&self) -> Option<usize> {
        self.outer()
            .iter()
            .try_fold(self.inner.len, |acc, axis| acc.checked_mul(axis.len))
    }

    pub fn offsets(&self) -> AffinePlanOffsets<R> {
        self.clone().into_offsets()
    }

    pub fn into_offsets(self) -> AffinePlanOffsets<R> {
        AffinePlanOffsets::new(self)
    }

    const fn first_run(&self) -> Run {
        Run {
            offset: self.base_offset,
            len: self.inner.len,
            stride: self.inner.stride,
        }
    }

    #[inline]
    pub fn fold_runs<B, F>(&self, init: B, mut f: F) -> B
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
        let Some(mut steps) = R::Buffer::try_filled(0_usize, rest.len()) else {
            return init;
        };
        let mut acc = init;
        let mut run = self.first_run();
        let mut base = run.offset;
        loop {
            run.offset = base;
            for _ in 0..nearest.len {
                acc = f(acc, run);
                run.offset = run.offset.wrapping_add(nearest.stride);
            }
            let Some(next) = advance(rest, steps.as_mut(), base) else {
                return acc;
            };
            base = next;
        }
    }
}

pub unsafe trait AffineTraversal: Layout {
    fn unordered_plan(&self) -> Option<AffinePlan<Self::NDim>>;
    fn ordered_plan(&self, order: Order) -> Option<AffinePlan<Self::NDim>>;

    fn lane_plan(&self, _axis: usize) -> Option<LanePlan<Self::NDim>> {
        None
    }
}

fn collect_extended_axes<R, I>(logical_axes: I) -> Option<R::Buffer<AffineAxis>>
where
    R: AxisBacking,
    I: IntoIterator<Item = AffineAxis>,
{
    let axes = logical_axes.into_iter();
    let mut extended = R::Buffer::empty_for(axes.size_hint().0);
    for axis in axes {
        if axis.is_empty() {
            extended.keep_first(0);
            extended.try_push(AffineAxis::new(0, 0))?;
            return Some(extended);
        }
        if axis.len > 1 {
            extended.try_push(axis)?;
        }
    }
    Some(extended)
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
        let outer = self.plan.outer.as_ref();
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
