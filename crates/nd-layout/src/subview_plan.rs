use core::cmp::Ordering;

use crate::{ConstRank, Layout, Shape};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilePlan<OuterL, InnerL> {
    outer: OuterL,
    inner: InnerL,
}

impl<OuterL, InnerL> TilePlan<OuterL, InnerL> {
    #[must_use]
    pub const fn new(outer: OuterL, inner: InnerL) -> Self {
        Self { outer, inner }
    }

    #[must_use]
    pub const fn outer(&self) -> &OuterL {
        &self.outer
    }

    #[must_use]
    pub const fn inner(&self) -> &InnerL {
        &self.inner
    }

    #[must_use]
    pub fn into_parts(self) -> (OuterL, InnerL) {
        (self.outer, self.inner)
    }

    #[must_use]
    pub fn len(&self) -> Option<usize>
    where
        OuterL: Layout,
    {
        self.outer.shape().size()
    }

    #[must_use]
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
    #[must_use]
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

    #[must_use]
    pub const fn full_count(&self) -> usize {
        self.full_count
    }

    #[must_use]
    pub const fn full_chunk(&self) -> &SubL {
        &self.full_chunk
    }

    #[must_use]
    pub const fn chunk_stride(&self) -> isize {
        self.chunk_stride
    }

    #[must_use]
    pub const fn remainder(&self) -> Option<&(SubL, isize)> {
        self.remainder.as_ref()
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        if self.remainder.is_some() {
            self.full_count + 1
        } else {
            self.full_count
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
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

pub unsafe trait Lanes: Layout + Sized {
    type Outer: Layout;
    type Lane: Layout<NDim = ConstRank<1>>;

    #[must_use]
    fn lanes_plan(&self, axis: usize) -> Option<TilePlan<Self::Outer, Self::Lane>>;
}

pub unsafe trait ExactChunks: Layout + Sized {
    type Outer: Layout;
    type Chunk: Layout;

    #[must_use]
    fn exact_chunks_plan(
        &self,
        chunk_shape: &Self::Shape,
    ) -> Option<TilePlan<Self::Outer, Self::Chunk>>;
}

pub unsafe trait Windows: Layout + Sized {
    type Outer: Layout;
    type Window: Layout;

    #[must_use]
    fn windows_plan(
        &self,
        window_shape: &Self::Shape,
    ) -> Option<TilePlan<Self::Outer, Self::Window>>;
}

pub unsafe trait AxisChunks: Layout + Sized {
    #[must_use]
    fn axis_chunks_plan(&self, axis: usize, chunk_size: usize) -> Option<AxisChunkPlan<Self>>;
}

pub unsafe trait AxisWindows: Layout + Sized {
    type Outer: Layout;
    type Window: Layout;

    #[must_use]
    fn axis_windows_plan(
        &self,
        axis: usize,
        window_size: usize,
    ) -> Option<TilePlan<Self::Outer, Self::Window>>;
}
