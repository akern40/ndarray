use core::iter::FusedIterator;

use crate::{
    AffineAxis, AffinePlan, AffineTraversal, AxisBacking, AxisWindows, ConstRank, Extent,
    IndexSpace, Lanes, Layout, Order, Ranked, Run, ShapeN, StepAxis, TilePlan,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaneLayout {
    shape: ShapeN<1>,
    stride: isize,
}

impl LaneLayout {
    pub fn try_new(len: usize, stride: isize) -> Option<Self> {
        if len > 1 {
            let steps = isize::try_from(len - 1).ok()?;
            let _ = steps.checked_mul(stride)?;
        }
        Some(Self {
            shape: ShapeN::new([len]),
            stride,
        })
    }

    pub const fn len(self) -> usize {
        self.shape.as_array()[0]
    }

    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    pub const fn stride(self) -> isize {
        self.stride
    }
}

impl Ranked for LaneLayout {
    type NDim = ConstRank<1>;

    fn ndim(&self) -> usize {
        1
    }
}

impl IndexSpace for LaneLayout {
    type Shape = ShapeN<1>;
    type Index = [usize; 1];

    fn shape(&self) -> &Self::Shape {
        &self.shape
    }

    fn contains(&self, index: &Self::Index) -> bool {
        index[0] < self.len()
    }
}

#[derive(Clone, Debug)]
pub struct LaneOffsets {
    front: usize,
    back: usize,
    stride: isize,
}

impl LaneOffsets {
    const fn new(len: usize, stride: isize) -> Self {
        Self {
            front: 0,
            back: len,
            stride,
        }
    }

    fn offset_at(&self, index: usize) -> Option<isize> {
        isize::try_from(index).ok()?.checked_mul(self.stride)
    }
}

impl Iterator for LaneOffsets {
    type Item = isize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let index = self.front;
        self.front += 1;
        self.offset_at(index)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.back.saturating_sub(self.front);
        (remaining, Some(remaining))
    }
}

impl DoubleEndedIterator for LaneOffsets {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        self.offset_at(self.back)
    }
}

impl ExactSizeIterator for LaneOffsets {}

impl FusedIterator for LaneOffsets {}

unsafe impl Layout for LaneLayout {
    type Offsets<'a> = LaneOffsets;
    type IntoOffsets = LaneOffsets;

    fn offset(&self, index: &Self::Index) -> Option<isize> {
        if index[0] >= self.len() {
            return None;
        }
        isize::try_from(index[0]).ok()?.checked_mul(self.stride)
    }

    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        self.offset(index).unwrap_or(0)
    }

    fn extent(&self) -> Option<Extent> {
        let len = self.len();
        if len == 0 {
            return None;
        }
        Extent::ORIGIN.with_axis(AffineAxis::new(len, self.stride))
    }

    fn is_unique(&self) -> bool {
        self.len() <= 1 || self.stride != 0
    }

    fn forward_contiguous_len(&self) -> Option<usize> {
        (self.len() <= 1 || self.stride == 1).then_some(self.len())
    }

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        (axis == 0).then_some(self.stride)
    }

    fn offsets(&self, _order: Order) -> Self::Offsets<'_> {
        LaneOffsets::new(self.len(), self.stride)
    }

    fn into_offsets(self, _order: Order) -> Self::IntoOffsets {
        LaneOffsets::new(self.len(), self.stride)
    }

    #[inline]
    fn fold_ordered_runs<B, F>(&self, _order: Order, init: B, mut f: F) -> B
    where
        F: FnMut(B, Run) -> B,
    {
        let len = self.len();
        if len == 0 {
            return init;
        }
        f(
            init,
            Run {
                offset: 0,
                len,
                stride: self.stride,
            },
        )
    }

    #[inline]
    fn fold_unordered_runs<B, F>(&self, init: B, mut f: F) -> B
    where
        F: FnMut(B, Run) -> B,
    {
        let len = self.len();
        if len == 0 {
            return init;
        }
        if self.stride < 0
            && len > 1
            && let Some(neg_stride) = self.stride.checked_neg()
            && let Ok(span) = isize::try_from(len - 1)
            && let Some(base) = span.checked_mul(self.stride)
        {
            return f(
                init,
                Run {
                    offset: base,
                    len,
                    stride: neg_stride,
                },
            );
        }
        f(
            init,
            Run {
                offset: 0,
                len,
                stride: self.stride,
            },
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LanePlan<R: AxisBacking> {
    outer: AffinePlan<R>,
    lane: LaneLayout,
}

impl<R: AxisBacking> LanePlan<R> {
    pub const fn new(outer: AffinePlan<R>, lane: LaneLayout) -> Self {
        Self { outer, lane }
    }

    pub const fn outer(&self) -> &AffinePlan<R> {
        &self.outer
    }

    pub const fn lane(&self) -> LaneLayout {
        self.lane
    }

    pub fn into_parts(self) -> (AffinePlan<R>, LaneLayout) {
        (self.outer, self.lane)
    }

    pub fn len(&self) -> Option<usize> {
        self.outer.len()
    }

    pub const fn is_empty(&self) -> bool {
        self.outer.is_empty()
    }
}

unsafe impl Lanes for LaneLayout {
    type Outer = Self;
    type Lane = Self;

    fn lanes_plan(&self, axis: usize) -> Option<TilePlan<Self::Outer, Self::Lane>> {
        if axis != 0 {
            return None;
        }
        let outer = Self::try_new(1, 0)?;
        Some(TilePlan::new(outer, *self))
    }
}

unsafe impl StepAxis for LaneLayout {
    type Stepped = Self;

    #[inline]
    fn step_axis(self, axis: usize, step: isize) -> Option<(Self::Stepped, isize)> {
        if axis != 0 || step == 0 {
            return None;
        }
        let len = self.len();
        let abs_step = step.unsigned_abs();
        let new_len = if len == 0 {
            0
        } else if abs_step == 1 {
            len
        } else {
            len.div_ceil(abs_step)
        };
        if new_len == 0 {
            return Some((Self::try_new(0, self.stride)?, 0));
        }
        let first = if step > 0 { 0 } else { len - 1 };
        let translation = isize::try_from(first).ok()?.checked_mul(self.stride)?;
        let new_stride = if new_len <= 1 {
            self.stride
        } else {
            self.stride.checked_mul(step)?
        };
        Some((Self::try_new(new_len, new_stride)?, translation))
    }
}

unsafe impl AxisWindows for LaneLayout {
    type Outer = Self;
    type Window = Self;

    #[inline]
    fn axis_windows_plan(
        &self,
        axis: usize,
        window_size: usize,
    ) -> Option<TilePlan<Self::Outer, Self::Window>> {
        if axis != 0 || window_size == 0 {
            return None;
        }
        let len = self.len();
        if window_size > len {
            let outer = Self::try_new(0, 0)?;
            return Some(TilePlan::new(outer, *self));
        }
        let outer = Self::try_new(len - window_size + 1, self.stride)?;
        let inner = Self::try_new(window_size, self.stride)?;
        Some(TilePlan::new(outer, inner))
    }
}

unsafe impl AffineTraversal for LaneLayout {
    fn unordered_plan(&self) -> Option<AffinePlan<Self::NDim>> {
        AffinePlan::normalize_unordered([AffineAxis::new(self.len(), self.stride)])
    }

    fn ordered_plan(&self, _order: Order) -> Option<AffinePlan<Self::NDim>> {
        AffinePlan::normalize_ordered(Order::RowMajor, [AffineAxis::new(self.len(), self.stride)])
    }

    fn lane_plan(&self, axis: usize) -> Option<LanePlan<Self::NDim>> {
        if axis != 0 {
            return None;
        }
        let outer = AffinePlan::try_from_axes(0, &[AffineAxis::new(1, 1)])?;
        Some(LanePlan::new(outer, *self))
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn lane_layout_offsets_stay_within_bounds_and_uniqueness_holds() {
        let len: usize = kani::any();
        let stride: isize = kani::any();
        kani::assume(len <= 4);
        kani::assume((-8..=8).contains(&stride));

        let Some(layout) = LaneLayout::try_new(len, stride) else {
            return;
        };

        let bounds = layout.extent();
        if len == 0 {
            assert!(bounds.is_none());
            assert!(layout.offsets(Order::RowMajor).next().is_none());
            return;
        }

        let Extent {
            min: min_off,
            max: max_off,
        } = bounds.expect("non-empty lane has bounds");
        let i: usize = kani::any();
        kani::assume(i < len);
        let off = layout.offset(&[i]).expect("in-bounds index has offset");
        assert!(off >= min_off && off <= max_off);

        let j: usize = kani::any();
        kani::assume(j < len && i != j);
        let off_j = layout.offset(&[j]).expect("in-bounds index has offset");
        if layout.is_unique() {
            assert_ne!(off, off_j);
        }

        if let Some(plan) = layout.ordered_plan(Order::RowMajor) {
            assert_eq!(plan.base_offset(), 0);
            if let Some(inner) = plan.inner() {
                assert!(inner.len() <= len);
                let step: usize = kani::any();
                kani::assume(step < inner.len());
                let off_p = isize::try_from(step)
                    .ok()
                    .and_then(|s| s.checked_mul(inner.stride()))
                    .expect("plan step within bounds");
                assert!(off_p >= min_off && off_p <= max_off);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn lane_layout_step_axis_and_axis_windows_stay_within_bounds() {
        let len: usize = kani::any();
        let stride: isize = kani::any();
        kani::assume(len <= 4);
        kani::assume((-6..=6).contains(&stride));

        let Some(layout) = LaneLayout::try_new(len, stride) else {
            return;
        };

        let step: isize = kani::any();
        kani::assume((-4..=4).contains(&step));
        if let Some((stepped, translation)) = layout.step_axis(0, step) {
            if stepped.len() > 0 {
                let Extent {
                    min: min_off,
                    max: max_off,
                } = layout.extent().expect("non-empty bounds");
                let i: usize = kani::any();
                kani::assume(i < stepped.len());
                let off = stepped.offset(&[i]).expect("in-bounds stepped offset");
                let total = translation.checked_add(off).expect("no overflow");
                assert!(total >= min_off && total <= max_off);

                let j: usize = kani::any();
                kani::assume(j < stepped.len() && i != j);
                let off_j = stepped.offset(&[j]).expect("in-bounds stepped offset");
                let total_j = translation.checked_add(off_j).expect("no overflow");
                if layout.is_unique() {
                    assert!(stepped.is_unique());
                    assert_ne!(total, total_j);
                }
            }
        }

        let win: usize = kani::any();
        kani::assume(win <= 5);
        if let Some(plan) = layout.axis_windows_plan(0, win) {
            if plan.outer().len() > 0 {
                let Extent {
                    min: min_off,
                    max: max_off,
                } = layout.extent().expect("non-empty bounds");
                let o: usize = kani::any();
                let w: usize = kani::any();
                kani::assume(o < plan.outer().len());
                kani::assume(w < plan.inner().len());
                let base = plan.outer().offset(&[o]).expect("outer offset");
                let rel = plan.inner().offset(&[w]).expect("inner offset");
                let total = base.checked_add(rel).expect("no overflow");
                assert!(total >= min_off && total <= max_off);
                if layout.is_unique() {
                    assert!(plan.inner().is_unique());
                }
            }
        }
    }
}
