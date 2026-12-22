use crate::{AffinePlan, AxisBacking, AxisChunkPlan, Extent, Layout, Run, TilePlan};

pub unsafe trait Bounded {
    fn bounds(&self) -> Option<Extent>;
}

unsafe impl<L: Layout> Bounded for L {
    #[inline]
    fn bounds(&self) -> Option<Extent> {
        Layout::extent(self)
    }
}

unsafe impl<R: AxisBacking> Bounded for AffinePlan<R> {
    #[inline]
    fn bounds(&self) -> Option<Extent> {
        self.extent()
    }
}

unsafe impl Bounded for Run {
    #[inline]
    fn bounds(&self) -> Option<Extent> {
        self.extent()
    }
}

unsafe impl<OuterL: Bounded, InnerL: Bounded> Bounded for TilePlan<OuterL, InnerL> {
    #[inline]
    fn bounds(&self) -> Option<Extent> {
        self.extent()
    }
}

unsafe impl<L: Bounded> Bounded for AxisChunkPlan<L> {
    #[inline]
    fn bounds(&self) -> Option<Extent> {
        self.extent()
    }
}

unsafe impl Bounded for Option<Extent> {
    #[inline]
    fn bounds(&self) -> Option<Extent> {
        *self
    }
}
