use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use core::mem::MaybeUninit;

use crate::Storage;

pub unsafe trait RawCursor: Copy {
    type Item;

    unsafe fn advance(&mut self, stride: isize);

    unsafe fn read(&self) -> Self::Item;

    #[inline]
    unsafe fn fold_run<B, F>(mut self, len: usize, stride: isize, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        if len == 0 {
            return init;
        }
        let mut i = 0_usize;
        loop {
            let item = unsafe { self.read() };
            init = f(init, item);
            i += 1;
            if i == len {
                break;
            }
            unsafe { self.advance(stride) };
        }
        init
    }

    #[inline]
    unsafe fn write_mapped_run<U, F>(
        mut self,
        len: usize,
        stride: isize,
        dst: &mut [MaybeUninit<U>],
        mut f: F,
    ) where
        F: FnMut(Self::Item) -> U,
    {
        if len == 0 {
            return;
        }
        let Some(dst) = dst.get_mut(..len) else {
            return;
        };
        if let Some((last, head)) = dst.split_last_mut() {
            for slot in head {
                let item = unsafe { self.read() };
                slot.write(f(item));
                unsafe { self.advance(stride) };
            }
            let item = unsafe { self.read() };
            last.write(f(item));
        }
    }
}

pub unsafe trait CursorStorage: Storage<Position = usize> {
    type Cursor<'a>: RawCursor
    where
        Self: 'a;

    fn cursor_len(&self) -> usize;

    unsafe fn cursor_at(&self, pos: usize) -> Self::Cursor<'_>;
}

pub struct PtrCursor<'a, T> {
    ptr: *const T,
    _marker: PhantomData<&'a T>,
}

impl<T> Clone for PtrCursor<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for PtrCursor<'_, T> {}

impl<T> fmt::Debug for PtrCursor<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PtrCursor").field("ptr", &self.ptr).finish()
    }
}

impl<'a, T> PtrCursor<'a, T> {
    #[inline]
    #[must_use]
    pub const unsafe fn from_ptr(ptr: *const T) -> Self {
        Self {
            ptr,
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_ptr(self) -> *const T {
        self.ptr
    }

    #[inline]
    #[must_use]
    pub unsafe fn as_slice(self, len: usize) -> &'a [T] {
        unsafe { core::slice::from_raw_parts(self.ptr, len) }
    }
}

unsafe impl<'a, T> RawCursor for PtrCursor<'a, T> {
    type Item = &'a T;

    #[inline]
    unsafe fn advance(&mut self, stride: isize) {
        self.ptr = unsafe { self.ptr.offset(stride) };
    }

    #[inline]
    unsafe fn read(&self) -> &'a T {
        unsafe { &*self.ptr }
    }

    #[inline]
    unsafe fn fold_run<B, F>(self, len: usize, stride: isize, mut init: B, mut f: F) -> B
    where
        F: FnMut(B, &'a T) -> B,
    {
        if len == 0 {
            return init;
        }
        if stride == 1 {
            let run = unsafe { core::slice::from_raw_parts(self.ptr, len) };
            return run.iter().fold(init, f);
        }
        let mut ptr = self.ptr;
        let mut i = 0_usize;
        loop {
            let elem = unsafe { &*ptr };
            init = f(init, elem);
            i += 1;
            if i == len {
                break;
            }
            ptr = unsafe { ptr.offset(stride) };
        }
        init
    }

    #[inline]
    unsafe fn write_mapped_run<U, F>(
        self,
        len: usize,
        stride: isize,
        dst: &mut [MaybeUninit<U>],
        mut f: F,
    ) where
        F: FnMut(&'a T) -> U,
    {
        if len == 0 {
            return;
        }
        let Some(dst) = dst.get_mut(..len) else {
            return;
        };
        if stride == 1 {
            let run = unsafe { core::slice::from_raw_parts(self.ptr, len) };
            for (slot, item) in dst.iter_mut().zip(run) {
                slot.write(f(item));
            }
            return;
        }
        let mut ptr = self.ptr;
        if let Some((last, head)) = dst.split_last_mut() {
            for slot in head {
                let elem = unsafe { &*ptr };
                slot.write(f(elem));
                ptr = unsafe { ptr.offset(stride) };
            }
            let elem = unsafe { &*ptr };
            last.write(f(elem));
        }
    }
}

unsafe impl<T> CursorStorage for &[T] {
    type Cursor<'a>
        = PtrCursor<'a, T>
    where
        Self: 'a;

    #[inline]
    fn cursor_len(&self) -> usize {
        self.len()
    }

    #[inline]
    unsafe fn cursor_at(&self, pos: usize) -> Self::Cursor<'_> {
        let ptr = unsafe { self.as_ptr().add(pos) };
        unsafe { PtrCursor::from_ptr(ptr) }
    }
}

unsafe impl<T> CursorStorage for &mut [T] {
    type Cursor<'a>
        = PtrCursor<'a, T>
    where
        Self: 'a;

    #[inline]
    fn cursor_len(&self) -> usize {
        self.len()
    }

    #[inline]
    unsafe fn cursor_at(&self, pos: usize) -> Self::Cursor<'_> {
        let ptr = unsafe { self.as_ptr().add(pos) };
        unsafe { PtrCursor::from_ptr(ptr) }
    }
}

unsafe impl<T> CursorStorage for Vec<T> {
    type Cursor<'a>
        = PtrCursor<'a, T>
    where
        Self: 'a;

    #[inline]
    fn cursor_len(&self) -> usize {
        self.len()
    }

    #[inline]
    unsafe fn cursor_at(&self, pos: usize) -> Self::Cursor<'_> {
        let ptr = unsafe { self.as_ptr().add(pos) };
        unsafe { PtrCursor::from_ptr(ptr) }
    }
}
