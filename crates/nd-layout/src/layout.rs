use crate::{
    AffinePlan, AxisStrides, Extent, IndexSpace, LanePlan, Order, Ranked, Shape, Traverse,
};

pub unsafe trait Layout: IndexSpace {
    fn offset(&self, index: &Self::Index) -> Option<isize>;

    fn offset_unchecked(&self, index: &Self::Index) -> isize;

    fn extent(&self) -> Option<Extent>;

    fn is_unique(&self) -> bool;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DensePlacement<L> {
    layout: L,
}

impl<L: Layout> DensePlacement<L> {
    pub fn try_new(layout: L) -> Option<Self> {
        let len = layout.shape().size()?;
        if len == 0 {
            return Some(Self { layout });
        }
        let dense = Extent::dense(len)?;
        (layout.is_unique() && layout.extent() == Some(dense)).then_some(Self { layout })
    }

    pub const unsafe fn new_unchecked(layout: L) -> Self {
        Self { layout }
    }

    pub const fn layout(&self) -> &L {
        &self.layout
    }

    pub fn into_inner(self) -> L {
        self.layout
    }
}

impl<L: Layout> Ranked for DensePlacement<L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.layout.ndim()
    }
}

impl<L: Layout> IndexSpace for DensePlacement<L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.layout.shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.layout.contains(index)
    }
}

unsafe impl<L: Layout> Layout for DensePlacement<L> {
    fn offset(&self, index: &Self::Index) -> Option<isize> {
        self.layout.offset(index)
    }

    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        self.layout.offset_unchecked(index)
    }

    fn extent(&self) -> Option<Extent> {
        self.layout.extent()
    }

    fn is_unique(&self) -> bool {
        self.layout.is_unique()
    }
}

impl<L: AxisStrides> AxisStrides for DensePlacement<L> {
    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.layout.axis_stride(axis)
    }
}

impl<L: Traverse> Traverse for DensePlacement<L> {
    fn unordered_plan(&self) -> Option<AffinePlan<Self::NDim>> {
        self.layout.unordered_plan()
    }

    fn ordered_plan(&self, order: Order) -> Option<AffinePlan<Self::NDim>> {
        self.layout.ordered_plan(order)
    }

    fn lane_plan(&self, axis: usize) -> Option<LanePlan<Self::NDim>> {
        self.layout.lane_plan(axis)
    }
}
