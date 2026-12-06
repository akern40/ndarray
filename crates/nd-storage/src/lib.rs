#![no_std]

extern crate alloc;

mod bits;
mod cursor;

use alloc::vec::Vec;

pub use bits::{BitCursor, BitSlice};
pub use cursor::{CursorStorage, PtrCursor, RawCursor};

pub trait Storage {
    type Elem;
    type Position;

    fn displace(&self, position: &Self::Position, offset: isize) -> Option<Self::Position>;

    fn contains_position(&self, position: &Self::Position) -> bool;
}

pub trait RefAccess: Storage {
    fn get(&self, position: &Self::Position) -> Option<&Self::Elem>;
}

pub trait MutAccess: RefAccess {
    fn get_mut(&mut self, position: &Self::Position) -> Option<&mut Self::Elem>;
}

pub trait IntoElements: Storage + Sized {
    type Elements: Iterator<Item = Self::Elem>;

    fn into_elements(self) -> Self::Elements;
}

pub trait ContiguousMemory: RefAccess<Position = usize> {
    fn as_slice(&self) -> &[Self::Elem];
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
    type Position = usize;

    fn displace(&self, position: &Self::Position, offset: isize) -> Option<Self::Position> {
        displace_index(*position, offset, self.len())
    }

    fn contains_position(&self, position: &Self::Position) -> bool {
        *position < self.len()
    }
}

impl<T> RefAccess for &[T] {
    fn get(&self, position: &Self::Position) -> Option<&Self::Elem> {
        <[T]>::get(self, *position)
    }
}

impl<T> ContiguousMemory for &[T] {
    fn as_slice(&self) -> &[Self::Elem] {
        self
    }
}

impl<T> Storage for &mut [T] {
    type Elem = T;
    type Position = usize;

    fn displace(&self, position: &Self::Position, offset: isize) -> Option<Self::Position> {
        displace_index(*position, offset, self.len())
    }

    fn contains_position(&self, position: &Self::Position) -> bool {
        *position < self.len()
    }
}

impl<T> RefAccess for &mut [T] {
    fn get(&self, position: &Self::Position) -> Option<&Self::Elem> {
        <[T]>::get(self, *position)
    }
}

impl<T> MutAccess for &mut [T] {
    fn get_mut(&mut self, position: &Self::Position) -> Option<&mut Self::Elem> {
        <[T]>::get_mut(self, *position)
    }
}

impl<T> ContiguousMemory for &mut [T] {
    fn as_slice(&self) -> &[Self::Elem] {
        self
    }
}

impl<T> Storage for Vec<T> {
    type Elem = T;
    type Position = usize;

    fn displace(&self, position: &Self::Position, offset: isize) -> Option<Self::Position> {
        displace_index(*position, offset, self.len())
    }

    fn contains_position(&self, position: &Self::Position) -> bool {
        *position < self.len()
    }
}

impl<T> RefAccess for Vec<T> {
    fn get(&self, position: &Self::Position) -> Option<&Self::Elem> {
        self.as_slice().get(*position)
    }
}

impl<T> MutAccess for Vec<T> {
    fn get_mut(&mut self, position: &Self::Position) -> Option<&mut Self::Elem> {
        self.as_mut_slice().get_mut(*position)
    }
}

impl<T> ContiguousMemory for Vec<T> {
    fn as_slice(&self) -> &[Self::Elem] {
        self.as_slice()
    }
}

impl<T> IntoElements for Vec<T> {
    type Elements = alloc::vec::IntoIter<T>;

    fn into_elements(self) -> Self::Elements {
        self.into_iter()
    }
}
