use core::ops::Deref;

use crate::RefAccess;

pub trait RefRunAccess: RefAccess {
    type Run<'a>: Deref<Target = [Self::Elem]>
    where
        Self: 'a;

    fn run<'a>(&'a self, position: &Self::Position, len: usize) -> Option<Self::Run<'a>>;
}
