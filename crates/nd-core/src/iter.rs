use core::fmt;

use nd_layout::Layout;
use nd_storage::{Cursor, CursorStorage};

use crate::ArrayBase;

pub struct OffsetIter<'a, S: CursorStorage, L: Layout + 'a> {
    storage: &'a S,
    zero_position: usize,
    offsets: L::Offsets<'a>,
}

impl<'a, S: CursorStorage, L: Layout + 'a> OffsetIter<'a, S, L> {
    pub(crate) fn new(array: &'a ArrayBase<S, L>) -> Self {
        Self {
            storage: array.storage(),
            zero_position: array.zero_position(),
            offsets: array.layout().offsets(),
        }
    }
}

impl<S: CursorStorage, L: Layout> fmt::Debug for OffsetIter<'_, S, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffsetIter").finish_non_exhaustive()
    }
}

impl<'a, S: CursorStorage, L: Layout + 'a> Iterator for OffsetIter<'a, S, L>
where
    S::Cursor: 'a,
{
    type Item = <S::Cursor as Cursor>::Item<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.offsets.next()?;
        let Some(position) = self.storage.displace(self.zero_position, offset) else {
            unreachable!()
        };
        if position >= self.storage.cursor_len() {
            return None;
        }
        let cursor = unsafe { self.storage.cursor_at(position) };
        Some(unsafe { cursor.read() })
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
        let len = storage.cursor_len();
        self.offsets.fold(init, |accum, offset| {
            let Some(position) = storage.displace(zero_position, offset) else {
                unreachable!()
            };
            assert!(position < len);
            let cursor = unsafe { storage.cursor_at(position) };
            let value = unsafe { cursor.read() };
            f(accum, value)
        })
    }
}
