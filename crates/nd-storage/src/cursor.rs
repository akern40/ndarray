use core::fmt;
use core::ptr::NonNull;

use crate::Storage;

pub trait Cursor: Copy {
    type Elem;
    type Item<'a>
    where
        Self: 'a;

    unsafe fn advance(&mut self, stride: isize);

    unsafe fn read<'a>(&self) -> Self::Item<'a>
    where
        Self: 'a;

    #[inline]
    unsafe fn fold_run<'a, B, F>(mut self, len: usize, stride: isize, mut init: B, mut f: F) -> B
    where
        Self: 'a,
        F: FnMut(B, Self::Item<'a>) -> B,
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
}

pub trait CursorMut: Cursor {
    type ItemMut<'a>
    where
        Self: 'a;

    unsafe fn read_mut<'a>(&mut self) -> Self::ItemMut<'a>
    where
        Self: 'a;
}

pub unsafe trait CursorStorage: Storage {
    type Cursor: Cursor<Elem = Self::Elem>;

    fn cursor_len(&self) -> usize;

    #[inline]
    fn is_dense(&self) -> bool {
        false
    }

    unsafe fn cursor_at(&self, pos: usize) -> Self::Cursor;
}

pub unsafe trait CursorStorageMut: CursorStorage
where
    Self::Cursor: CursorMut,
{
    unsafe fn cursor_at_mut(&mut self, pos: usize) -> Self::Cursor;
}

pub unsafe trait StableStorage: CursorStorage {}

pub struct PtrCursor<T> {
    ptr: NonNull<T>,
}

impl<T> Clone for PtrCursor<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for PtrCursor<T> {}

impl<T> fmt::Debug for PtrCursor<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PtrCursor").field("ptr", &self.ptr).finish()
    }
}

impl<T> PtrCursor<T> {
    #[inline]
    pub const fn from_ptr(ptr: NonNull<T>) -> Self {
        Self { ptr }
    }

    #[inline]
    pub const fn as_ptr(self) -> NonNull<T> {
        self.ptr
    }

    #[inline]
    pub unsafe fn as_slice<'a>(self, len: usize) -> &'a [T]
    where
        T: 'a,
    {
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), len) }
    }
}

impl<T> Cursor for PtrCursor<T> {
    type Elem = T;
    type Item<'a>
        = &'a T
    where
        Self: 'a;

    #[inline]
    unsafe fn advance(&mut self, stride: isize) {
        self.ptr = unsafe { self.ptr.offset(stride) };
    }

    #[inline]
    unsafe fn read<'a>(&self) -> &'a T
    where
        Self: 'a,
    {
        unsafe { self.ptr.as_ref() }
    }

    #[inline]
    unsafe fn fold_run<'a, B, F>(self, len: usize, stride: isize, mut init: B, mut f: F) -> B
    where
        Self: 'a,
        F: FnMut(B, &'a T) -> B,
    {
        if len == 0 {
            return init;
        }
        if stride == 0 {
            let item = unsafe { self.ptr.as_ref() };
            return (0..len).fold(init, |acc, _| f(acc, item));
        }
        if stride == 1 {
            let run = unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), len) };
            return run.iter().fold(init, f);
        }
        let mut ptr = self.ptr;
        let mut i = 0_usize;
        loop {
            let elem = unsafe { ptr.as_ref() };
            init = f(init, elem);
            i += 1;
            if i == len {
                break;
            }
            ptr = unsafe { ptr.offset(stride) };
        }
        init
    }
}

impl<T> CursorMut for PtrCursor<T> {
    type ItemMut<'a>
        = &'a mut T
    where
        Self: 'a;

    #[inline]
    unsafe fn read_mut<'a>(&mut self) -> &'a mut T
    where
        Self: 'a,
    {
        unsafe { self.ptr.as_mut() }
    }
}

unsafe impl<T> CursorStorage for &[T] {
    type Cursor = PtrCursor<T>;

    #[inline]
    fn cursor_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn is_dense(&self) -> bool {
        true
    }

    #[inline]
    unsafe fn cursor_at(&self, pos: usize) -> Self::Cursor {
        let base = NonNull::from(*self).cast::<T>();
        let ptr = unsafe { base.add(pos) };
        PtrCursor::from_ptr(ptr)
    }
}

unsafe impl<T> CursorStorage for &mut [T] {
    type Cursor = PtrCursor<T>;

    #[inline]
    fn cursor_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn is_dense(&self) -> bool {
        true
    }

    #[inline]
    unsafe fn cursor_at(&self, pos: usize) -> Self::Cursor {
        let base = NonNull::from(&**self).cast::<T>();
        let ptr = unsafe { base.add(pos) };
        PtrCursor::from_ptr(ptr)
    }
}

unsafe impl<T> CursorStorageMut for &mut [T] {
    #[inline]
    unsafe fn cursor_at_mut(&mut self, pos: usize) -> Self::Cursor {
        let base = unsafe { NonNull::new_unchecked(self.as_mut_ptr()) };
        let ptr = unsafe { base.add(pos) };
        PtrCursor::from_ptr(ptr)
    }
}
