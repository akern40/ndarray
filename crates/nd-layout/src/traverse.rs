use core::fmt;
use core::iter::FusedIterator;

use crate::{
    AffineAxis, AffinePlan, AffinePlanOffsets, AxisBacking, AxisBuffer, Extent, IndexOwned,
    IndexSpace, LaneLayout, LanePlan, Layout, Order, Ranked, Run, Shape,
};

pub trait AxisStrides: Layout {
    fn axis_stride(&self, _axis: usize) -> Option<isize> {
        None
    }
}

pub trait Traverse: AxisStrides {
    fn unordered_plan(&self) -> Option<AffinePlan<Self::NDim>> {
        let axes = stride_axes(self)?;
        AffinePlan::normalize_unordered(axes.as_ref().iter().copied())
    }

    fn ordered_plan(&self, order: Order) -> Option<AffinePlan<Self::NDim>> {
        let axes = stride_axes(self)?;
        AffinePlan::normalize_ordered(order, axes.as_ref().iter().copied())
    }

    fn lane_plan(&self, axis: usize) -> Option<LanePlan<Self::NDim>> {
        let axes = stride_axes(self)?;
        let lane = axes.as_ref().get(axis)?;
        let inner = LaneLayout::try_new(lane.len(), lane.stride())?;
        let outer = AffinePlan::normalize_ordered(
            Order::RowMajor,
            axes.as_ref()
                .iter()
                .enumerate()
                .filter(|&(index, _)| index != axis)
                .map(|(_, &other)| other),
        )?;
        Some(LanePlan::new(outer, inner))
    }
}

fn stride_axes<L>(layout: &L) -> Option<<L::NDim as AxisBacking>::Buffer<AffineAxis>>
where
    L: AxisStrides + ?Sized,
{
    let shape = layout.shape();
    let ndim = shape.ndim();
    let mut axes = <L::NDim as AxisBacking>::Buffer::empty_for(ndim);
    for axis in 0..ndim {
        axes.try_push(AffineAxis::new(
            shape.axis_len(axis)?,
            layout.axis_stride(axis)?,
        ))?;
    }
    Some(axes)
}

#[inline]
pub fn has_disjoint_strides<L: AxisStrides>(layout: &L) -> bool {
    stride_axes(layout)
        .and_then(|axes| AffinePlan::<L::NDim>::normalize_unordered(axes.as_ref().iter().copied()))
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
pub fn fold_runs<L, B, F>(layout: &L, order: Option<Order>, init: B, f: F) -> B
where
    L: Traverse,
    F: FnMut(B, Run) -> B,
{
    fold_plan_runs(checked_plan(layout, order), layout, order, init, f)
}

#[inline]
pub fn fold_disjoint_runs<L, B, F>(layout: &L, order: Option<Order>, init: B, f: F) -> B
where
    L: Traverse,
    F: FnMut(B, Run) -> B,
{
    let plan = checked_plan(layout, order).filter(AffinePlan::is_unique);
    fold_plan_runs(plan, layout, order, init, f)
}
