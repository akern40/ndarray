use core::fmt;

use nd_layout::Layout;
use nd_storage::RefAccess;

use crate::ArrayBase;

pub struct IndexIter<'a, S: RefAccess, L: Layout> {
    storage: &'a S,
    layout: &'a L,
    zero_position: &'a S::Position,
    indices: L::Indices<'a>,
}

impl<'a, S: RefAccess, L: Layout> IndexIter<'a, S, L> {
    pub(crate) fn new(array: &'a ArrayBase<S, L>) -> Self {
        Self {
            storage: &array.storage,
            layout: &array.layout,
            zero_position: &array.zero_position,
            indices: array.layout.indices(),
        }
    }
}

impl<S: RefAccess, L: Layout> fmt::Debug for IndexIter<'_, S, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndexIter").finish_non_exhaustive()
    }
}

impl<'a, S: RefAccess, L: Layout> Iterator for IndexIter<'a, S, L> {
    type Item = S::Ref<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let index = self.indices.next()?;
        let Some(offset) = self.layout.offset(&index) else {
            unreachable!()
        };
        let Some(position) = self.storage.displace(self.zero_position, offset) else {
            unreachable!()
        };
        let Some(value) = self.storage.get(&position) else {
            unreachable!()
        };
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}

pub struct IndexedIter<'a, S: RefAccess, L: Layout> {
    storage: &'a S,
    layout: &'a L,
    zero_position: &'a S::Position,
    indices: L::Indices<'a>,
}

impl<'a, S: RefAccess, L: Layout> IndexedIter<'a, S, L> {
    pub(crate) fn new(array: &'a ArrayBase<S, L>) -> Self {
        Self {
            storage: &array.storage,
            layout: &array.layout,
            zero_position: &array.zero_position,
            indices: array.layout.indices(),
        }
    }
}

impl<S: RefAccess, L: Layout> fmt::Debug for IndexedIter<'_, S, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IndexedIter").finish_non_exhaustive()
    }
}

impl<'a, S: RefAccess, L: Layout> Iterator for IndexedIter<'a, S, L> {
    type Item = (L::Index, S::Ref<'a>);

    fn next(&mut self) -> Option<Self::Item> {
        let index = self.indices.next()?;
        let Some(offset) = self.layout.offset(&index) else {
            unreachable!()
        };
        let Some(position) = self.storage.displace(self.zero_position, offset) else {
            unreachable!()
        };
        let Some(value) = self.storage.get(&position) else {
            unreachable!()
        };
        Some((index, value))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}

pub struct OffsetIter<'a, S: RefAccess, L: Layout + 'a> {
    storage: &'a S,
    zero_position: &'a S::Position,
    offsets: L::Offsets<'a>,
}

impl<'a, S: RefAccess, L: Layout + 'a> OffsetIter<'a, S, L> {
    pub(crate) fn new(array: &'a ArrayBase<S, L>) -> Self {
        Self {
            storage: &array.storage,
            zero_position: &array.zero_position,
            offsets: array.layout.offsets(),
        }
    }
}

impl<S: RefAccess, L: Layout> fmt::Debug for OffsetIter<'_, S, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffsetIter").finish_non_exhaustive()
    }
}

impl<'a, S: RefAccess, L: Layout + 'a> Iterator for OffsetIter<'a, S, L> {
    type Item = S::Ref<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.offsets.next()?;
        let Some(position) = self.storage.displace(self.zero_position, offset) else {
            unreachable!()
        };
        let Some(value) = self.storage.get(&position) else {
            unreachable!()
        };
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }
}
