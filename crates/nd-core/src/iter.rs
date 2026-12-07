use core::fmt;

use nd_layout::Layout;
use nd_storage::Cursor;

use crate::ArrayRef;

pub struct OffsetIter<'a, C: Cursor, L: Layout + 'a> {
    cursor: C,
    offsets: L::Offsets<'a>,
}

unsafe impl<'a, C: Cursor, L: Layout + 'a> Send for OffsetIter<'a, C, L>
where
    C::Elem: Sync,
    L::Offsets<'a>: Send,
{
}

unsafe impl<'a, C: Cursor, L: Layout + 'a> Sync for OffsetIter<'a, C, L>
where
    C::Elem: Sync,
    L::Offsets<'a>: Sync,
{
}

impl<'a, C: Cursor, L: Layout + 'a> OffsetIter<'a, C, L> {
    pub(crate) fn new(array: &'a ArrayRef<C, L>) -> Self {
        Self {
            cursor: array.cursor(),
            offsets: array.layout().offsets(),
        }
    }
}

impl<C: Cursor, L: Layout> fmt::Debug for OffsetIter<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffsetIter").finish_non_exhaustive()
    }
}

impl<'a, C: Cursor + 'a, L: Layout + 'a> Iterator for OffsetIter<'a, C, L> {
    type Item = C::Item<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let offset = self.offsets.next()?;
        let mut cursor = self.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { cursor.read() })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }

    fn fold<Acc, G>(self, init: Acc, mut f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        let base = self.cursor;
        self.offsets.fold(init, |accum, offset| {
            let mut cursor = base;
            unsafe { cursor.advance(offset) };
            let value = unsafe { cursor.read() };
            f(accum, value)
        })
    }
}
