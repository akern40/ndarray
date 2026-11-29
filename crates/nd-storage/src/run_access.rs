use core::ops::Deref;

use crate::RefAccess;

pub trait RefRunAccess: RefAccess {
    type Run<'a>: Deref<Target = [Self::Elem]> + IntoIterator<Item = Self::Ref<'a>>
    where
        Self: 'a;

    fn run<'a>(&'a self, position: &Self::Position, len: usize) -> Option<Self::Run<'a>>;
}
