#![no_std]

extern crate alloc;

mod cursor;

use alloc::vec::Vec;

pub use cursor::{Cursor, CursorStorage, PtrCursor, StableStorage};

pub trait Storage {
    type Elem;

    fn displace(&self, position: usize, offset: isize) -> Option<usize>;

    fn contains_position(&self, position: usize) -> bool;
}

pub trait MutAccess: Storage {
    fn get_mut(&mut self, position: usize) -> Option<&mut Self::Elem>;
}

pub trait IntoElements: Storage + Sized {
    type Elements: Iterator<Item = Self::Elem>;

    fn into_elements(self) -> Self::Elements;
}

fn displace_index(position: usize, offset: isize, len: usize) -> Option<usize> {
    if position > len {
        return None;
    }
    let position = if offset >= 0 {
        position.checked_add(usize::try_from(offset).ok()?)
    } else {
        position.checked_sub(offset.unsigned_abs())
    }?;
    (position <= len).then_some(position)
}

impl<T> Storage for &[T] {
    type Elem = T;

    fn displace(&self, position: usize, offset: isize) -> Option<usize> {
        displace_index(position, offset, self.len())
    }

    fn contains_position(&self, position: usize) -> bool {
        position < self.len()
    }
}

impl<T> Storage for &mut [T] {
    type Elem = T;

    fn displace(&self, position: usize, offset: isize) -> Option<usize> {
        displace_index(position, offset, self.len())
    }

    fn contains_position(&self, position: usize) -> bool {
        position < self.len()
    }
}

impl<T> MutAccess for &mut [T] {
    fn get_mut(&mut self, position: usize) -> Option<&mut Self::Elem> {
        <[T]>::get_mut(self, position)
    }
}

impl<T> Storage for Vec<T> {
    type Elem = T;

    fn displace(&self, position: usize, offset: isize) -> Option<usize> {
        displace_index(position, offset, self.len())
    }

    fn contains_position(&self, position: usize) -> bool {
        position < self.len()
    }
}

impl<T> MutAccess for Vec<T> {
    fn get_mut(&mut self, position: usize) -> Option<&mut Self::Elem> {
        self.as_mut_slice().get_mut(position)
    }
}

impl<T> IntoElements for Vec<T> {
    type Elements = alloc::vec::IntoIter<T>;

    fn into_elements(self) -> Self::Elements {
        self.into_iter()
    }
}
