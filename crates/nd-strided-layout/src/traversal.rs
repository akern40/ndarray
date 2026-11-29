use core::fmt;

use nd_core::{OffsetIter, PositionRunIter, PositionalTraversal, RefTraversal};
use nd_storage::RefRunAccess;

use crate::{StridedLayout, UnitStrideRuns};

#[derive(Debug, Clone, Copy, Default)]
pub struct StridedRunTraversal;

pub struct StridedRunIter<'a, S: RefRunAccess, const N: usize> {
    inner: StridedRunIterInner<'a, S, N>,
}

enum StridedRunIterInner<'a, S: RefRunAccess, const N: usize> {
    Runs(PositionRunIter<'a, S, UnitStrideRuns<N>>),
    Positional(OffsetIter<'a, S, StridedLayout<N>>),
}

impl<S: RefRunAccess, const N: usize> RefTraversal<S, StridedLayout<N>> for StridedRunTraversal {
    type Iter<'a>
        = StridedRunIter<'a, S, N>
    where
        S: 'a,
        StridedLayout<N>: 'a,
        Self: 'a;

    fn iter<'a>(
        self,
        storage: &'a S,
        layout: &'a StridedLayout<N>,
        zero_position: &'a S::Position,
    ) -> Self::Iter<'a>
    where
        Self: 'a,
    {
        if let Some(runs) = layout.unit_stride_runs() {
            let element_len = runs.element_len();
            return StridedRunIter {
                inner: StridedRunIterInner::Runs(PositionRunIter::new(
                    storage,
                    zero_position,
                    runs,
                    element_len,
                )),
            };
        }
        StridedRunIter {
            inner: StridedRunIterInner::Positional(RefTraversal::iter(
                PositionalTraversal,
                storage,
                layout,
                zero_position,
            )),
        }
    }
}

impl<S: RefRunAccess, const N: usize> fmt::Debug for StridedRunIter<'_, S, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StridedRunIter").finish_non_exhaustive()
    }
}

impl<'a, S, const N: usize> Iterator for StridedRunIter<'a, S, N>
where
    S: RefRunAccess,
{
    type Item = S::Ref<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            StridedRunIterInner::Runs(iter) => iter.next(),
            StridedRunIterInner::Positional(iter) => iter.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.inner {
            StridedRunIterInner::Runs(iter) => iter.size_hint(),
            StridedRunIterInner::Positional(iter) => iter.size_hint(),
        }
    }

    fn fold<Acc, G>(self, init: Acc, f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        match self.inner {
            StridedRunIterInner::Runs(iter) => iter.fold(init, f),
            StridedRunIterInner::Positional(iter) => iter.fold(init, f),
        }
    }
}
