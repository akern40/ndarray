#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use core::mem::ManuallyDrop;
use core::ptr::NonNull;

use nd_storage::{
    CursorStorage, CursorStorageMut, IntoElements, PtrCursor, StableStorage, Storage,
};

pub struct OwnedBuf<T> {
    ptr: NonNull<T>,
    len: usize,
    capacity: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send> Send for OwnedBuf<T> {}
unsafe impl<T: Sync> Sync for OwnedBuf<T> {}

impl<T> OwnedBuf<T> {
    #[inline]
    #[must_use]
    pub fn from_vec(vec: Vec<T>) -> Self {
        let mut vec = ManuallyDrop::new(vec);
        let len = vec.len();
        let capacity = vec.capacity();
        let ptr = unsafe { NonNull::new_unchecked(vec.as_mut_ptr()) };
        Self {
            ptr,
            len,
            capacity,
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        let this = ManuallyDrop::new(self);
        unsafe { Vec::from_raw_parts(this.ptr.as_ptr(), this.len, this.capacity) }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    #[must_use]
    pub const fn as_ptr(&self) -> NonNull<T> {
        self.ptr
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for OwnedBuf<T> {
    fn drop(&mut self) {
        let _vec = unsafe { Vec::from_raw_parts(self.ptr.as_ptr(), self.len, self.capacity) };
    }
}

impl<T: Clone> Clone for OwnedBuf<T> {
    fn clone(&self) -> Self {
        Self::from_vec(self.as_slice().to_vec())
    }
}

impl<T> Default for OwnedBuf<T> {
    fn default() -> Self {
        Self::from_vec(Vec::new())
    }
}

impl<T> From<Vec<T>> for OwnedBuf<T> {
    #[inline]
    fn from(vec: Vec<T>) -> Self {
        Self::from_vec(vec)
    }
}

impl<T> From<OwnedBuf<T>> for Vec<T> {
    #[inline]
    fn from(buf: OwnedBuf<T>) -> Self {
        buf.into_vec()
    }
}

impl<T: fmt::Debug> fmt::Debug for OwnedBuf<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl<T: PartialEq> PartialEq for OwnedBuf<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq> Eq for OwnedBuf<T> {}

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

impl<T> Storage for OwnedBuf<T> {
    type Elem = T;

    #[inline]
    fn displace(&self, position: usize, offset: isize) -> Option<usize> {
        displace_index(position, offset, self.len)
    }

    #[inline]
    fn contains_position(&self, position: usize) -> bool {
        position < self.len
    }
}

unsafe impl<T> CursorStorage for OwnedBuf<T> {
    type Cursor = PtrCursor<T>;

    #[inline]
    fn cursor_len(&self) -> usize {
        self.len
    }

    #[inline]
    fn is_dense(&self) -> bool {
        true
    }

    #[inline]
    unsafe fn cursor_at(&self, pos: usize) -> Self::Cursor {
        let ptr = unsafe { self.ptr.add(pos) };
        PtrCursor::from_ptr(ptr)
    }
}

unsafe impl<T> CursorStorageMut for OwnedBuf<T> {
    #[inline]
    unsafe fn cursor_at_mut(&mut self, pos: usize) -> Self::Cursor {
        let ptr = unsafe { self.ptr.add(pos) };
        PtrCursor::from_ptr(ptr)
    }
}

unsafe impl<T> StableStorage for OwnedBuf<T> {}

impl<T> IntoElements for OwnedBuf<T> {
    type Elements = alloc::vec::IntoIter<T>;

    fn into_elements(self) -> Self::Elements {
        self.into_vec().into_iter()
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use nd_storage::Cursor;

    #[kani::proof]
    #[kani::unwind(6)]
    fn owned_buf_cursor_survives_move_and_round_trips() {
        let len: usize = kani::any();
        kani::assume(len <= 4);
        let mut vec = Vec::with_capacity(len);
        let mut i = 0_usize;
        while i < len {
            vec.push(kani::any::<u8>());
            i += 1;
        }
        let expected_first = vec.first().copied();
        let buf = OwnedBuf::from_vec(vec);
        let cursor = if len > 0 {
            Some(unsafe { buf.cursor_at(0) })
        } else {
            None
        };
        let moved = buf;
        if let Some(c) = cursor {
            let val = unsafe { *c.read() };
            assert!(Some(val) == expected_first);
        }
        let back = moved.into_vec();
        assert!(back.len() == len);
        assert!(back.first().copied() == expected_first);
    }

    #[kani::proof]
    fn owned_buf_zst_round_trip() {
        let len: usize = kani::any();
        kani::assume(len <= 8);
        let vec = alloc::vec![(); len];
        let buf = OwnedBuf::from_vec(vec);
        assert!(buf.len() == len);
        let back = buf.into_vec();
        assert!(back.len() == len);
    }
}
