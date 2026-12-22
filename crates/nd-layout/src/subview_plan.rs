use core::cmp::Ordering;

use crate::{
    AffineAxis, Bounded, ConstRank, Extent, InBounds, InBoundsTiles, Layout, Shape, Translate,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilePlan<OuterL, InnerL> {
    outer: OuterL,
    inner: InnerL,
}

impl<OuterL, InnerL> TilePlan<OuterL, InnerL> {
    pub const fn new(outer: OuterL, inner: InnerL) -> Self {
        Self { outer, inner }
    }

    pub const fn outer(&self) -> &OuterL {
        &self.outer
    }

    pub const fn inner(&self) -> &InnerL {
        &self.inner
    }

    pub fn into_parts(self) -> (OuterL, InnerL) {
        (self.outer, self.inner)
    }

    #[inline]
    pub fn extent(&self) -> Option<Extent>
    where
        OuterL: Bounded,
        InnerL: Bounded,
    {
        let outer = self.outer.bounds()?;
        let inner = self.inner.bounds()?;
        Some(outer.sum(inner).unwrap_or(Extent::FULL))
    }

    pub fn len(&self) -> Option<usize>
    where
        OuterL: Layout,
    {
        self.outer.shape().size()
    }

    pub fn is_empty(&self) -> bool
    where
        OuterL: Layout,
    {
        self.outer.shape().size() == Some(0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxisChunkPlan<SubL> {
    full_count: usize,
    full_chunk: SubL,
    chunk_stride: isize,
    remainder: Option<(SubL, isize)>,
}

impl<SubL> AxisChunkPlan<SubL> {
    pub const fn new(
        full_count: usize,
        full_chunk: SubL,
        chunk_stride: isize,
        remainder: Option<(SubL, isize)>,
    ) -> Self {
        Self {
            full_count,
            full_chunk,
            chunk_stride,
            remainder,
        }
    }

    #[inline]
    pub fn extent(&self) -> Option<Extent>
    where
        SubL: Bounded,
    {
        let steps = AffineAxis::new(self.full_count, self.chunk_stride);
        let full = self
            .full_chunk
            .bounds()
            .filter(|_| self.full_count > 0)
            .map(|chunk| chunk.with_axis(steps).unwrap_or(Extent::FULL));
        let last = self.remainder.as_ref().and_then(|(chunk, offset)| {
            let chunk = chunk.bounds()?;
            Some(chunk.shifted(*offset).unwrap_or(Extent::FULL))
        });
        match (full, last) {
            (Some(full), Some(last)) => Some(full.hull(last)),
            (full, last) => full.or(last),
        }
    }

    pub const fn full_count(&self) -> usize {
        self.full_count
    }

    pub const fn full_chunk(&self) -> &SubL {
        &self.full_chunk
    }

    pub const fn chunk_stride(&self) -> isize {
        self.chunk_stride
    }

    pub const fn remainder(&self) -> Option<&(SubL, isize)> {
        self.remainder.as_ref()
    }

    pub const fn len(&self) -> usize {
        if self.remainder.is_some() {
            self.full_count + 1
        } else {
            self.full_count
        }
    }

    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn chunk_at(&self, index: usize) -> Option<(&SubL, isize)> {
        match index.cmp(&self.full_count) {
            Ordering::Less => {
                let step = isize::try_from(index).ok()?;
                let offset = step.checked_mul(self.chunk_stride)?;
                Some((&self.full_chunk, offset))
            }
            Ordering::Equal => {
                let (layout, offset) = self.remainder.as_ref()?;
                Some((layout, *offset))
            }
            Ordering::Greater => None,
        }
    }
}

pub trait Lanes: Layout + Sized {
    type Outer: Layout;
    type Lane: Layout<NDim = ConstRank<1>>;

    fn lanes_plan<P: Translate>(
        this: &InBounds<P, Self>,
        axis: usize,
    ) -> Option<InBoundsTiles<P, Self::Outer, Self::Lane>>;
}

pub trait ExactChunks: Layout + Sized {
    type Outer: Layout;
    type Chunk: Layout;

    fn exact_chunks_plan<P: Translate>(
        this: &InBounds<P, Self>,
        chunk_shape: &Self::Shape,
    ) -> Option<InBoundsTiles<P, Self::Outer, Self::Chunk>>;
}

pub trait Windows: Layout + Sized {
    type Outer: Layout;
    type Window: Layout;

    fn windows_plan<P: Translate>(
        this: &InBounds<P, Self>,
        window_shape: &Self::Shape,
    ) -> Option<InBoundsTiles<P, Self::Outer, Self::Window>>;
}

pub trait AxisChunks: Layout + Sized {
    fn axis_chunks_plan<P: Translate>(
        this: &InBounds<P, Self>,
        axis: usize,
        chunk_size: usize,
    ) -> Option<InBounds<P, AxisChunkPlan<Self>>>;
}

pub trait AxisWindows: Layout + Sized {
    type Outer: Layout;
    type Window: Layout;

    fn axis_windows_plan<P: Translate>(
        this: &InBounds<P, Self>,
        axis: usize,
        window_size: usize,
    ) -> Option<InBoundsTiles<P, Self::Outer, Self::Window>>;
}
