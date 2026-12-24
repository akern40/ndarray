//! Traits and implementations for storage backing.

use std::ptr::NonNull;

use crate::cursor::{Cursor, CursorMut};

/// Types that store elements backing an array.
///
/// Storage in ndarray can take many forms, but all of them
/// must present an interface (this trait) that _look_ like
/// a contiguous slice of `0..len()` elements. For example,
/// a sparse 10x10 array may only keep 10 elements in memory,
/// but `len()` must report 100.
///
/// # Safety
///
/// 1. The storage contains at least `len()` elements for the lifetime of the `len(&self)` borrow.
/// 2. Every position in `0..len()` represents a valid `Elem`
/// 3. The provided cursor from `cursor_at` may be moved anywhere in `0..=len()` for the lifetime of the `cursor_at` borrow.
pub unsafe trait Storage {
    type Elem;
    type Cursor: Cursor<Elem = Self::Elem>;

    fn len(&self) -> usize;

    fn cursor_at(&self, pos: usize) -> Option<Self::Cursor>;
}

pub unsafe trait StorageMut: Storage
where
    Self::Cursor: CursorMut,
{
    fn cursor_at_mut(&mut self, pos: usize) -> Option<Self::Cursor>;
}

pub unsafe trait InlineStorage: Storage
where
    Self::Cursor: Cursor<Word = Self::Word>,
{
    type Word;

    fn as_slice(&self) -> &[Self::Word];

    fn as_slice_mut(&mut self) -> &mut [Self::Word];
}

unsafe impl<T> Storage for [T] {
    type Elem = T;

    type Cursor = NonNull<T>;

    fn len(&self) -> usize {
        self.len()
    }

    fn cursor_at(&self, pos: usize) -> Option<Self::Cursor> {
        match pos <= self.len() {
            false => None,
            true => Some({
                let base = unsafe { NonNull::new_unchecked(self.as_ptr() as *mut T) };
                unsafe { base.add(pos) }
            }),
        }
    }
}

unsafe impl<T> StorageMut for [T] {
    fn cursor_at_mut(&mut self, pos: usize) -> Option<Self::Cursor> {
        match pos <= self.len() {
            false => None,
            true => Some({
                let base = unsafe { NonNull::new_unchecked(self.as_mut_ptr()) };
                unsafe { base.add(pos) }
            }),
        }
    }
}

unsafe impl<T> InlineStorage for [T] {
    type Word = T;

    fn as_slice(&self) -> &[Self::Word] {
        self
    }

    fn as_slice_mut(&mut self) -> &mut [Self::Word] {
        self
    }
}
