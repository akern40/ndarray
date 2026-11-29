use nd_layout::Layout;
use nd_storage::RefAccess;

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
