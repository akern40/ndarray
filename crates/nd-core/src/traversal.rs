use core::fmt;

use nd_layout::{IndexSpace, Layout, Shape, StridedLayout};
use nd_storage::{RefAccess, SliceStorage};

use crate::OffsetIter;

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
pub struct SliceStridedTraversal;

pub struct SliceStridedIter<'a, 'data, T, const N: usize> {
    inner: SliceStridedIterInner<'a, 'data, T, N>,
}

enum SliceStridedIterInner<'a, 'data, T, const N: usize> {
    Contiguous(core::slice::Iter<'data, T>),
    Positional(OffsetIter<'a, SliceStorage<'data, T>, StridedLayout<N>>),
}

impl<'data, T, const N: usize> RefTraversal<SliceStorage<'data, T>, StridedLayout<N>>
    for SliceStridedTraversal
{
    type Iter<'a>
        = SliceStridedIter<'a, 'data, T, N>
    where
        SliceStorage<'data, T>: 'a,
        StridedLayout<N>: 'a,
        Self: 'a;

    fn iter<'a>(
        self,
        storage: &'a SliceStorage<'data, T>,
        layout: &'a StridedLayout<N>,
        zero_position: &'a usize,
    ) -> Self::Iter<'a>
    where
        Self: 'a,
    {
        if let Some(len) = layout.forward_contiguous_len()
            && Some(len) == layout.shape().size()
            && let Some(slice) = storage.slice(*zero_position, len)
        {
            return SliceStridedIter {
                inner: SliceStridedIterInner::Contiguous(slice.iter()),
            };
        }
        SliceStridedIter {
            inner: SliceStridedIterInner::Positional(OffsetIter::from_parts(
                storage,
                layout,
                zero_position,
            )),
        }
    }
}

impl<T, const N: usize> fmt::Debug for SliceStridedIter<'_, '_, T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SliceStridedIter").finish_non_exhaustive()
    }
}

impl<'data, T, const N: usize> Iterator for SliceStridedIter<'_, 'data, T, N> {
    type Item = &'data T;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            SliceStridedIterInner::Contiguous(iter) => iter.next(),
            SliceStridedIterInner::Positional(iter) => iter.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.inner {
            SliceStridedIterInner::Contiguous(iter) => iter.size_hint(),
            SliceStridedIterInner::Positional(iter) => iter.size_hint(),
        }
    }

    fn fold<Acc, G>(self, init: Acc, f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        match self.inner {
            SliceStridedIterInner::Contiguous(iter) => iter.fold(init, f),
            SliceStridedIterInner::Positional(iter) => iter.fold(init, f),
        }
    }
}

#[cfg(test)]
mod tests {
    use nd_layout::ShapeN;

    use super::{SliceStridedIterInner, SliceStridedTraversal};
    use crate::RefTraversal;
    use nd_storage::SliceStorage;

    #[test]
    fn contiguous_layout_selects_contiguous_iteration() {
        let data = [0, 1, 2, 3];
        let storage = SliceStorage::new(&data);
        let layout = nd_layout::StridedLayout::try_new(ShapeN::new([2, 2]), [2, 1]);
        assert!(layout.is_some());
        if let Some(layout) = layout {
            let iter = SliceStridedTraversal.iter(&storage, &layout, &0);
            assert!(matches!(iter.inner, SliceStridedIterInner::Contiguous(_)));
        }
    }

    #[test]
    fn noncontiguous_layout_selects_positional_iteration() {
        let data = [0, 1, 2, 3, 4, 5];
        let storage = SliceStorage::new(&data);
        let layout = nd_layout::StridedLayout::try_new(ShapeN::new([2, 2]), [3, 1]);
        assert!(layout.is_some());
        if let Some(layout) = layout {
            let iter = SliceStridedTraversal.iter(&storage, &layout, &0);
            assert!(matches!(iter.inner, SliceStridedIterInner::Positional(_)));
        }
    }
}
