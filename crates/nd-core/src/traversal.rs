use core::fmt;

use nd_layout::{Layout, Shape, UnorderedRuns};
use nd_storage::{RefAccess, RefRunAccess};

use crate::{OffsetIter, PositionRunIter};

pub trait RefTraversal<S: RefAccess, L: Layout> {
    type Iter<'a>: Iterator<Item = S::Ref<'a>>
    where
        S: 'a,
        L: 'a,
        Self: 'a;

    fn iter<'a>(
        self,
        storage: &'a S,
        layout: &'a L,
        zero_position: &'a S::Position,
    ) -> Self::Iter<'a>
    where
        Self: 'a;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PositionalTraversal;

impl<S: RefAccess, L: Layout> RefTraversal<S, L> for PositionalTraversal {
    type Iter<'a>
        = OffsetIter<'a, S, L>
    where
        S: 'a,
        L: 'a,
        Self: 'a;

    fn iter<'a>(
        self,
        storage: &'a S,
        layout: &'a L,
        zero_position: &'a S::Position,
    ) -> Self::Iter<'a>
    where
        Self: 'a,
    {
        OffsetIter::from_parts(storage, layout, zero_position)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RunTraversal;

pub struct RunIter<'a, S: RefRunAccess, L: UnorderedRuns> {
    inner: RunIterInner<'a, S, L>,
}

enum RunIterInner<'a, S: RefRunAccess, L: UnorderedRuns> {
    Runs(PositionRunIter<'a, S, L::Runs<'a>>),
    Positional(OffsetIter<'a, S, L>),
}

impl<S: RefRunAccess, L: UnorderedRuns> RefTraversal<S, L> for RunTraversal {
    type Iter<'a>
        = RunIter<'a, S, L>
    where
        S: 'a,
        L: 'a,
        Self: 'a;

    fn iter<'a>(
        self,
        storage: &'a S,
        layout: &'a L,
        zero_position: &'a S::Position,
    ) -> Self::Iter<'a>
    where
        Self: 'a,
    {
        if let Some(runs) = layout.unordered_runs()
            && let Some(element_len) = layout.shape().size()
        {
            return RunIter {
                inner: RunIterInner::Runs(PositionRunIter::new(
                    storage,
                    zero_position,
                    runs,
                    element_len,
                )),
            };
        }
        RunIter {
            inner: RunIterInner::Positional(RefTraversal::iter(
                PositionalTraversal,
                storage,
                layout,
                zero_position,
            )),
        }
    }
}

impl<S: RefRunAccess, L: UnorderedRuns> fmt::Debug for RunIter<'_, S, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunIter").finish_non_exhaustive()
    }
}

impl<'a, S, L> Iterator for RunIter<'a, S, L>
where
    S: RefRunAccess,
    L: UnorderedRuns,
{
    type Item = S::Ref<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            RunIterInner::Runs(iter) => iter.next(),
            RunIterInner::Positional(iter) => iter.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.inner {
            RunIterInner::Runs(iter) => iter.size_hint(),
            RunIterInner::Positional(iter) => iter.size_hint(),
        }
    }

    fn fold<Acc, G>(self, init: Acc, f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        match self.inner {
            RunIterInner::Runs(iter) => iter.fold(init, f),
            RunIterInner::Positional(iter) => iter.fold(init, f),
        }
    }
}
