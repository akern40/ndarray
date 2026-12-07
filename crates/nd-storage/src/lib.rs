#![no_std]

mod cursor;

pub use cursor::{Cursor, CursorMut, CursorStorage, CursorStorageMut, PtrCursor, StableStorage};

pub trait Storage {
    type Elem;

    fn displace(&self, position: usize, offset: isize) -> Option<usize>;

    fn contains_position(&self, position: usize) -> bool;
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
