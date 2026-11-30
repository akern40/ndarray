use core::fmt;

use nd_layout::Layout;
use nd_storage::RefAccess;

use crate::ArrayBase;

pub struct OffsetIter<'a, S: RefAccess, L: Layout + 'a> {
    storage: &'a S,
    zero_position: &'a S::Position,
    offsets: L::Offsets<'a>,
}

impl<'a, S: RefAccess, L: Layout + 'a> OffsetIter<'a, S, L> {
    pub(crate) fn new(array: &'a ArrayBase<S, L>) -> Self {
        Self {
            storage: array.storage(),
            zero_position: array.zero_position(),
            offsets: array.layout().offsets(),
        }
    }
}

impl<S: RefAccess, L: Layout> fmt::Debug for OffsetIter<'_, S, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffsetIter").finish_non_exhaustive()
    }
}

impl<'a, S: RefAccess, L: Layout + 'a> Iterator for OffsetIter<'a, S, L> {
    type Item = &'a S::Elem;

    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.offsets.next()?;
        let Some(position) = self.storage.displace(self.zero_position, offset) else {
            unreachable!()
        };
        self.storage.get(&position)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }

    fn fold<Acc, G>(self, init: Acc, mut f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        let storage = self.storage;
        let zero_position = self.zero_position;
        self.offsets.fold(init, |accum, offset| {
            let Some(position) = storage.displace(zero_position, offset) else {
                unreachable!()
            };
            let Some(value) = storage.get(&position) else {
                unreachable!()
            };
            f(accum, value)
        })
    }
}
