use core::fmt;
use core::iter::FusedIterator;

use crate::{
    AffineAxis, AffinePlan, AffinePlanOffsets, Extent, IndexOwned, IndexSpace, LaneLayout,
    LanePlan, Layout, Order, Ranked, Run, Shape,
};

pub trait AxisStrides: Layout {
    fn axis_stride(&self, _axis: usize) -> Option<isize> {
        None
    }
}

pub trait Traverse: AxisStrides {
    #[inline]
    fn unordered_plan(&self) -> Option<AffinePlan<Self::NDim>> {
        AffinePlan::try_normalize_unordered(stride_axes(self).rev())
    }

    #[inline]
    fn ordered_plan(&self, order: Order) -> Option<AffinePlan<Self::NDim>> {
        AffinePlan::try_normalize_ordered(order, stride_axes(self))
    }

    #[inline]
    fn lane_plan(&self, axis: usize) -> Option<LanePlan<Self::NDim>> {
        let lane = stride_axis(self, axis)?;
        let inner = LaneLayout::try_new(lane.len(), lane.stride())?;
        let outer = AffinePlan::try_normalize_ordered(
            Order::RowMajor,
            (0..self.shape().ndim())
                .filter(|&other| other != axis)
                .map(|other| stride_axis(self, other)),
        )?;
        Some(LanePlan::new(outer, inner))
    }
}

#[inline]
fn stride_axis<L: AxisStrides + ?Sized>(layout: &L, axis: usize) -> Option<AffineAxis> {
    Some(AffineAxis::new(
        layout.shape().axis_len(axis)?,
        layout.axis_stride(axis)?,
    ))
}

#[inline]
fn stride_axes<L: AxisStrides + ?Sized>(
    layout: &L,
) -> impl DoubleEndedIterator<Item = Option<AffineAxis>> {
    (0..layout.shape().ndim()).map(|axis| stride_axis(layout, axis))
}

#[inline]
pub fn has_disjoint_strides<L: AxisStrides>(layout: &L) -> bool {
    AffinePlan::<L::NDim>::try_normalize_unordered(stride_axes(layout).rev())
        .is_some_and(|plan| plan.is_unique())
}

impl<L: IndexSpace> IndexSpace for &L {
    type Shape = L::Shape;
    type Index = L::Index;

    #[inline]
    fn shape(&self) -> &Self::Shape {
        (**self).shape()
    }

    #[inline]
    fn contains(&self, index: &Self::Index) -> bool {
        (**self).contains(index)
    }
}

unsafe impl<L: Layout> Layout for &L {
    #[inline]
    fn offset(&self, index: &Self::Index) -> Option<isize> {
        (**self).offset(index)
    }

    #[inline]
    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        (**self).offset_unchecked(index)
    }

    #[inline]
    fn extent(&self) -> Option<Extent> {
        (**self).extent()
    }

    #[inline]
    fn is_unique(&self) -> bool {
        (**self).is_unique()
    }
}

impl<L: AxisStrides> AxisStrides for &L {
    #[inline]
    fn axis_stride(&self, axis: usize) -> Option<isize> {
        (**self).axis_stride(axis)
    }
}

impl<L: Traverse> Traverse for &L {
    #[inline]
    fn unordered_plan(&self) -> Option<AffinePlan<Self::NDim>> {
        (**self).unordered_plan()
    }

    #[inline]
    fn ordered_plan(&self, order: Order) -> Option<AffinePlan<Self::NDim>> {
        (**self).ordered_plan(order)
    }

    #[inline]
    fn lane_plan(&self, axis: usize) -> Option<LanePlan<Self::NDim>> {
        (**self).lane_plan(axis)
    }
}

#[inline]
fn checked_plan<L: Traverse>(layout: &L, order: Option<Order>) -> Option<AffinePlan<L::NDim>> {
    let plan = match order {
        Some(order) => layout.ordered_plan(order),
        None => layout.unordered_plan(),
    }?;
    let stays_inside = match (plan.extent(), layout.extent()) {
        (None, _) => true,
        (Some(child), Some(parent)) => parent.contains(&child),
        (Some(_), None) => false,
    };
    (stays_inside && plan.len() == layout.shape().size()).then_some(plan)
}

#[inline]
fn coalesced_axis<L: AxisStrides>(layout: &L, order: Option<Order>) -> Option<AffineAxis> {
    let ndim = layout.shape().ndim();
    let mut whole = AffineAxis::UNIT;
    for step in 0..ndim {
        let axis = match order {
            Some(Order::ColMajor) => step,
            Some(Order::RowMajor) | None => ndim - 1 - step,
        };
        let axis = stride_axis(layout, axis)?;
        if axis.len() == 1 {
            continue;
        }
        whole = if whole.len() == 1 {
            axis
        } else {
            whole.merged_with(axis)?
        };
    }
    Some(whole)
}

#[inline]
fn single_run<L: AxisStrides>(layout: &L, order: Option<Order>) -> Option<Run> {
    let axis = coalesced_axis(layout, order)?;
    let reach = Extent::ORIGIN.with_axis(axis)?;
    let stays_inside = layout.extent()?.contains(&reach);
    (stays_inside && layout.shape().size() == Some(axis.len())).then_some(Run {
        offset: 0,
        len: axis.len(),
        stride: axis.stride(),
    })
}

pub struct Offsets<L: Layout> {
    source: OffsetSource<L>,
}

enum OffsetSource<L: Layout> {
    Plan(AffinePlanOffsets<L::NDim>),
    Indices(IndexOffsets<L>),
}

struct IndexOffsets<L: Layout> {
    layout: L,
    order: Order,
    next: Option<<L::Shape as IndexOwned>::OwnedIndex>,
    remaining: Option<usize>,
}

impl<L: Traverse> Offsets<L> {
    #[inline]
    pub fn new(layout: L, order: Order) -> Self {
        Self::from_plan(checked_plan(&layout, Some(order)), layout, order)
    }

    #[inline]
    fn from_plan(plan: Option<AffinePlan<L::NDim>>, layout: L, order: Order) -> Self {
        let source = plan.map_or_else(
            || OffsetSource::Indices(IndexOffsets::new(layout, order)),
            |plan| OffsetSource::Plan(plan.into_offsets()),
        );
        Self { source }
    }

    #[inline]
    pub fn disjoint(layout: L, order: Order) -> Self {
        let plan = checked_plan(&layout, Some(order)).filter(AffinePlan::is_unique);
        Self::from_plan(plan, layout, order)
    }
}

impl<L: Layout> IndexOffsets<L> {
    fn new(layout: L, order: Order) -> Self {
        let shape = layout.shape();
        let is_empty = shape.iter_lens().any(|len| len == 0);
        let next = (!is_empty).then(|| shape.zero_index());
        let remaining = shape.size();
        Self {
            layout,
            order,
            next,
            remaining,
        }
    }

    fn advance(&mut self) {
        let shape = self.layout.shape();
        let ndim = shape.ndim();
        let Some(index) = &mut self.next else {
            return;
        };
        let coords = L::Shape::index_as_mut_slice(index);
        for step in 0..ndim {
            let axis = match self.order {
                Order::RowMajor => ndim - 1 - step,
                Order::ColMajor => step,
            };
            let (Some(coord), Some(len)) = (coords.get_mut(axis), shape.axis_len(axis)) else {
                break;
            };
            *coord += 1;
            if *coord < len {
                return;
            }
            *coord = 0;
        }
        self.next = None;
    }
}

impl<L: Layout> Iterator for IndexOffsets<L> {
    type Item = isize;

    fn next(&mut self) -> Option<Self::Item> {
        let index = self.next.as_ref()?;
        let offset = self.layout.offset(L::Shape::index_ref(index))?;
        self.remaining = self.remaining.map(|remaining| remaining.saturating_sub(1));
        self.advance();
        Some(offset)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining.unwrap_or(0), self.remaining)
    }
}

impl<L: Layout> Iterator for Offsets<L> {
    type Item = isize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.source {
            OffsetSource::Plan(offsets) => offsets.next(),
            OffsetSource::Indices(offsets) => offsets.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.source {
            OffsetSource::Plan(offsets) => offsets.size_hint(),
            OffsetSource::Indices(offsets) => offsets.size_hint(),
        }
    }

    #[inline]
    fn fold<B, F>(self, init: B, f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        match self.source {
            OffsetSource::Plan(offsets) => offsets.fold(init, f),
            OffsetSource::Indices(offsets) => offsets.fold(init, f),
        }
    }
}

impl<L: Layout> FusedIterator for Offsets<L> {}

impl<L: Layout> fmt::Debug for Offsets<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Offsets")
            .field("size_hint", &self.size_hint())
            .finish_non_exhaustive()
    }
}

#[inline]
fn fold_plan_runs<L, B, F>(
    plan: Option<AffinePlan<L::NDim>>,
    layout: &L,
    order: Option<Order>,
    init: B,
    mut f: F,
) -> B
where
    L: Traverse,
    F: FnMut(B, Run) -> B,
{
    match plan {
        Some(plan) => plan.fold_runs(init, f),
        None => IndexOffsets::new(layout, order.unwrap_or(Order::RowMajor))
            .fold(init, |acc, offset| f(acc, Run::single(offset))),
    }
}

#[inline]
pub fn fold_runs<L, B, F>(layout: &L, order: Option<Order>, init: B, mut f: F) -> B
where
    L: Traverse,
    F: FnMut(B, Run) -> B,
{
    if let Some(run) = single_run(layout, order) {
        return f(init, run);
    }
    fold_plan_runs(checked_plan(layout, order), layout, order, init, f)
}

#[inline]
pub fn fold_disjoint_runs<L, B, F>(layout: &L, order: Option<Order>, init: B, mut f: F) -> B
where
    L: Traverse,
    F: FnMut(B, Run) -> B,
{
    if let Some(run) = single_run(layout, order).filter(|run| run.stride != 0 || run.len == 1) {
        return f(init, run);
    }
    let plan = checked_plan(layout, order).filter(AffinePlan::is_unique);
    fold_plan_runs(plan, layout, order, init, f)
}
