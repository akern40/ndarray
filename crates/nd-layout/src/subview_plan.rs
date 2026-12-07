use core::cmp::Ordering;

use crate::{AffinePlan, Layout};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilePlan<SubL> {
    outer: AffinePlan,
    inner: SubL,
}

impl<SubL> TilePlan<SubL> {
    #[must_use]
    pub const fn new(outer: AffinePlan, inner: SubL) -> Self {
        Self { outer, inner }
    }

    #[must_use]
    pub const fn outer(&self) -> &AffinePlan {
        &self.outer
    }

    #[must_use]
    pub const fn inner(&self) -> &SubL {
        &self.inner
    }

    #[must_use]
    pub fn into_parts(self) -> (AffinePlan, SubL) {
        (self.outer, self.inner)
    }

    #[must_use]
    pub fn len(&self) -> Option<usize> {
        self.outer.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.outer.is_empty()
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

pub unsafe trait ExactChunks: Layout + Sized {
    #[must_use]
    fn exact_chunks_plan(&self, chunk_shape: &Self::Shape) -> Option<TilePlan<Self>>;
}

pub unsafe trait Windows: Layout + Sized {
    #[must_use]
    fn windows_plan(&self, window_shape: &Self::Shape) -> Option<TilePlan<Self>>;
}

pub unsafe trait AxisChunks: Layout + Sized {
    #[must_use]
    fn axis_chunks_plan(&self, axis: usize, chunk_size: usize) -> Option<AxisChunkPlan<Self>>;
}
