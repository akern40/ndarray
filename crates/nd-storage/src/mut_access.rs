use core::ops::DerefMut;

use crate::RefAccess;

pub trait MutAccess: RefAccess {
    type Mut<'a>: DerefMut<Target = Self::Elem>
    where
        Self: 'a;

    fn get_mut(&mut self, position: &Self::Position) -> Option<Self::Mut<'_>>;
}
