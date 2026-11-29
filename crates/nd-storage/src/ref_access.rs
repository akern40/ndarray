use core::ops::Deref;

use crate::Storage;

pub trait RefAccess: Storage {
    type Ref<'a>: Deref<Target = Self::Elem>
    where
        Self: 'a;

    fn get(&self, position: &Self::Position) -> Option<Self::Ref<'_>>;
}
