use core::fmt;
use core::iter::FusedIterator;

use crate::affine_plan::walk_runs;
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
    #[inline]
    fn cached_plan(&self, _order: Option<Order>) -> Option<&AffinePlan<Self::NDim>> {
        None
    }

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
    fn cached_plan(&self, order: Option<Order>) -> Option<&AffinePlan<Self::NDim>> {
        (**self).cached_plan(order)
    }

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
fn describes<L: Layout>(plan: &AffinePlan<L::NDim>, layout: &L) -> bool {
    let stays_inside = match (plan.extent(), layout.extent()) {
        (None, _) => true,
        (Some(child), Some(parent)) => parent.contains(&child),
        (Some(_), None) => false,
    };
    stays_inside && plan.len() == layout.shape().size()
}

#[inline]
fn checked_plan<L: Traverse>(layout: &L, order: Option<Order>) -> Option<AffinePlan<L::NDim>> {
    let plan = match order {
        Some(order) => layout.ordered_plan(order),
        None => layout.unordered_plan(),
    }?;
    describes(&plan, layout).then_some(plan)
}

#[derive(Clone, Copy)]
enum Visit {
    Exactly(Order),
    AnyFrom(Order),
}

impl Visit {
    #[inline]
    const fn order(self) -> Order {
        match self {
            Self::Exactly(order) | Self::AnyFrom(order) => order,
        }
    }
}

struct AxisGroups<'l, L> {
    layout: &'l L,
    visit: Visit,
    step: usize,
    ndim: usize,
    reach: Extent,
    size: usize,
}

struct NotDirect;

struct AxisGroup {
    axis: AffineAxis,
    following: Option<AffineAxis>,
}

impl<'l, L: AxisStrides> AxisGroups<'l, L> {
    #[inline]
    fn new(layout: &'l L, visit: Visit) -> Self {
        Self {
            layout,
            visit,
            step: 0,
            ndim: layout.shape().ndim(),
            reach: Extent::ORIGIN,
            size: 1,
        }
    }

    #[inline]
    fn next_axis(&mut self) -> Result<Option<AffineAxis>, NotDirect> {
        while self.step < self.ndim {
            let axis = match self.visit.order() {
                Order::ColMajor => self.step,
                Order::RowMajor => self.ndim - 1 - self.step,
            };
            self.step += 1;
            let axis = stride_axis(self.layout, axis).ok_or(NotDirect)?;
            if axis.len() == 1 {
                continue;
            }
            self.reach = self.reach.with_axis(axis).ok_or(NotDirect)?;
            self.size = self.size.checked_mul(axis.len()).ok_or(NotDirect)?;
            if matches!(self.visit, Visit::AnyFrom(_)) && axis.stride() < 0 {
                return Err(NotDirect);
            }
            return Ok(Some(axis));
        }
        Ok(None)
    }

    #[inline]
    fn group_from(&mut self, first: AffineAxis) -> Option<AxisGroup> {
        let mut group = first;
        while let Some(axis) = self.next_axis().ok()? {
            if matches!(self.visit, Visit::AnyFrom(_)) && axis.nesting_key() < group.nesting_key() {
                return None;
            }
            match group.merged_with(axis) {
                Some(merged) => group = merged,
                None => {
                    return Some(AxisGroup {
                        axis: group,
                        following: Some(axis),
                    });
                }
            }
        }
        Some(AxisGroup {
            axis: group,
            following: None,
        })
    }

    #[inline]
    fn next_group(&mut self, first: Option<AffineAxis>) -> Option<AxisGroup> {
        match first {
            Some(first) => self.group_from(first),
            None => Some(AxisGroup {
                axis: AffineAxis::UNIT,
                following: None,
            }),
        }
    }

    #[inline]
    fn covers_layout(&self) -> bool {
        self.layout
            .extent()
            .is_some_and(|extent| extent.contains(&self.reach))
            && self.layout.shape().size() == Some(self.size)
    }
}

#[inline]
fn are_nested(inner: AffineAxis, nearest: AffineAxis, rest: &[AffineAxis]) -> bool {
    inner
        .reach_beyond(0)
        .and_then(|reach| nearest.reach_beyond(reach))
        .and_then(|reach| {
            rest.iter()
                .try_fold(reach, |reach, axis| axis.reach_beyond(reach))
        })
        .is_some()
}

#[inline]
fn try_fold_direct<L, B, F>(
    layout: &L,
    visit: Visit,
    access: Access,
    init: B,
    f: &mut F,
) -> Result<B, B>
where
    L: AxisStrides,
    F: FnMut(B, Run) -> B,
{
    let mut groups = AxisGroups::new(layout, visit);
    let Ok(first) = groups.next_axis() else {
        return Err(init);
    };
    let Some(inner) = groups.next_group(first) else {
        return Err(init);
    };
    let Some(nearest) = groups.next_group(inner.following) else {
        return Err(init);
    };
    let mut rest = <L::NDim as AxisBacking>::Buffer::<AffineAxis>::empty_for(0);
    let mut following = nearest.following;
    while following.is_some() {
        let Some(group) = groups.next_group(following) else {
            return Err(init);
        };
        if rest.try_push(group.axis).is_none() {
            return Err(init);
        }
        following = group.following;
    }
    let (inner, nearest, rest) = (inner.axis, nearest.axis, rest.as_ref());
    let is_allowed = match access {
        Access::Repeatable => true,
        Access::Disjoint => are_nested(inner, nearest, rest),
    };
    if !groups.covers_layout() || !is_allowed {
        return Err(init);
    }
    let first = Run {
        offset: 0,
        len: inner.len(),
        stride: inner.stride(),
    };
    Ok(walk_runs::<L::NDim, _, _>(first, nearest, rest, init, f))
}

#[derive(Clone, Copy)]
enum Access {
    Repeatable,
    Disjoint,
}

#[inline]
fn fold_direct<L, B, F>(
    layout: &L,
    order: Option<Order>,
    access: Access,
    init: B,
    f: &mut F,
) -> Result<B, B>
where
    L: AxisStrides,
    F: FnMut(B, Run) -> B,
{
    match order {
        Some(order) => try_fold_direct(layout, Visit::Exactly(order), access, init, f),
        None => try_fold_direct(layout, Visit::AnyFrom(Order::RowMajor), access, init, f).or_else(
            |init| try_fold_direct(layout, Visit::AnyFrom(Order::ColMajor), access, init, f),
        ),
    }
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
    if let Some(plan) = layout.cached_plan(order)
        && describes(plan, layout)
    {
        return plan.fold_runs(init, f);
    }
    let init = match fold_direct(layout, order, Access::Repeatable, init, &mut f) {
        Ok(folded) => return folded,
        Err(init) => init,
    };
    fold_plan_runs(checked_plan(layout, order), layout, order, init, f)
}

#[inline]
pub fn fold_disjoint_runs<L, B, F>(layout: &L, order: Option<Order>, init: B, mut f: F) -> B
where
    L: Traverse,
    F: FnMut(B, Run) -> B,
{
    if let Some(plan) = layout.cached_plan(order)
        && describes(plan, layout)
        && plan.is_unique()
    {
        return plan.fold_runs(init, f);
    }
    let init = match fold_direct(layout, order, Access::Disjoint, init, &mut f) {
        Ok(folded) => return folded,
        Err(init) => init,
    };
    let plan = checked_plan(layout, order).filter(AffinePlan::is_unique);
    fold_plan_runs(plan, layout, order, init, f)
}
