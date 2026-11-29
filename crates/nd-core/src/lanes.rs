use core::ops::Deref;

use nd_layout::Layout;
use nd_storage::RefAccess;

pub trait RefLane {
    type Elem;

    type Ref<'a>: Deref<Target = Self::Elem>
    where
        Self: 'a;

    type Iter<'a>: Iterator<Item = Self::Ref<'a>>
    where
        Self: 'a;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get(&self, index: usize) -> Option<Self::Ref<'_>>;

    fn iter(&self) -> Self::Iter<'_>;
}

impl<'data, T> RefLane for &'data [T] {
    type Elem = T;

    type Ref<'a>
        = &'data T
    where
        Self: 'a;

    type Iter<'a>
        = core::slice::Iter<'data, T>
    where
        Self: 'a;

    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    fn get(&self, index: usize) -> Option<Self::Ref<'_>> {
        <[T]>::get(self, index)
    }

    fn iter(&self) -> Self::Iter<'_> {
        <[T]>::iter(self)
    }
}

impl<'data, T, const N: usize> RefLane for &'data [T; N] {
    type Elem = T;

    type Ref<'a>
        = &'data T
    where
        Self: 'a;

    type Iter<'a>
        = core::slice::Iter<'data, T>
    where
        Self: 'a;

    fn len(&self) -> usize {
        N
    }

    fn get(&self, index: usize) -> Option<Self::Ref<'_>> {
        <[T]>::get(self.as_slice(), index)
    }

    fn iter(&self) -> Self::Iter<'_> {
        <[T]>::iter(self.as_slice())
    }
}

pub trait RefLanes<S: RefAccess, L: Layout> {
    type Lane<'a>
    where
        S: 'a,
        L: 'a,
        Self: 'a;

    type Lanes<'a>: Iterator<Item = Self::Lane<'a>>
    where
        S: 'a,
        L: 'a,
        Self: 'a;

    fn lanes<'a>(
        self,
        storage: &'a S,
        layout: &'a L,
        zero_position: &'a S::Position,
    ) -> Option<Self::Lanes<'a>>
    where
        Self: 'a;
}
