use alloc::vec::Vec;
use core::fmt;
use core::mem::MaybeUninit;

use nd_layout::{Layout, Shape};
use nd_storage::Cursor;

use crate::ArrayRef;

pub struct SliceWriter<'a, T> {
    buf: &'a mut [MaybeUninit<T>],
    written: usize,
}

impl<T> fmt::Debug for SliceWriter<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SliceWriter")
            .field("capacity", &self.buf.len())
            .field("written", &self.written)
            .finish()
    }
}

impl<'a, T> SliceWriter<'a, T> {
    fn new(buf: &'a mut [MaybeUninit<T>]) -> Self {
        Self { buf, written: 0 }
    }

    #[must_use]
    pub const fn written(&self) -> usize {
        self.written
    }

    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.buf.len() - self.written
    }

    pub fn push(&mut self, value: T) -> bool {
        let Some(slot) = self.buf.get_mut(self.written) else {
            return false;
        };
        slot.write(value);
        self.written += 1;
        true
    }

    pub fn write_mapped_slice<U, F>(&mut self, src: &[U], mut f: F) -> bool
    where
        F: FnMut(&U) -> T,
    {
        let Some(end) = self.written.checked_add(src.len()) else {
            return false;
        };
        let Some(dst) = self.buf.get_mut(self.written..end) else {
            return false;
        };
        for (slot, item) in dst.iter_mut().zip(src) {
            slot.write(f(item));
        }
        self.written = end;
        true
    }

    unsafe fn write_mapped_cursor<'b, C, F>(
        &mut self,
        cursor: C,
        len: usize,
        stride: isize,
        mut f: F,
    ) -> bool
    where
        C: Cursor + 'b,
        F: FnMut(C::Item<'b>) -> T,
    {
        let Some(end) = self.written.checked_add(len) else {
            return false;
        };
        let Some(dst) = self.buf.get_mut(self.written..end) else {
            return false;
        };
        let count = unsafe {
            cursor.fold_run(len, stride, 0_usize, |i, item| {
                let Some(slot) = dst.get_mut(i) else {
                    unreachable!();
                };
                slot.write(f(item));
                i + 1
            })
        };
        self.written += count;
        count == len
    }
}

pub trait FromArray<T> {
    fn from_exact<F>(len: usize, fill: F) -> Self
    where
        F: FnOnce(&mut SliceWriter<'_, T>);
}

impl<T> FromArray<T> for Vec<T> {
    fn from_exact<F>(len: usize, fill: F) -> Self
    where
        F: FnOnce(&mut SliceWriter<'_, T>),
    {
        let mut out = Self::with_capacity(len);
        let written = {
            let mut writer = SliceWriter::new(out.spare_capacity_mut());
            fill(&mut writer);
            writer.written()
        };
        unsafe {
            out.set_len(written);
        }
        out
    }
}

pub(crate) fn collect_mapped_array<'a, C, L, U, Out, F>(array: &'a ArrayRef<C, L>, mut f: F) -> Out
where
    C: Cursor,
    L: Layout,
    Out: FromArray<U>,
    F: FnMut(C::Item<'a>) -> U,
{
    let len = array
        .layout()
        .shape()
        .size()
        .unwrap_or_else(|| array.layout().offsets().count());
    let base = array.cursor();
    Out::from_exact(len, |writer| {
        array
            .layout()
            .fold_ordered_runs((), |(), offset, run_len, stride| {
                let mut cursor = base;
                unsafe { cursor.advance(offset) };
                let _ = unsafe { writer.write_mapped_cursor(cursor, run_len, stride, &mut f) };
            });
    })
}

pub struct Map<'a, C: Cursor, L: Layout, F> {
    array: &'a ArrayRef<C, L>,
    f: F,
}

impl<C: Cursor, L: Layout, F> fmt::Debug for Map<'_, C, L, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Map").finish_non_exhaustive()
    }
}

impl<'a, C: Cursor, L: Layout, F> Map<'a, C, L, F> {
    pub(crate) const fn new(array: &'a ArrayRef<C, L>, f: F) -> Self {
        Self { array, f }
    }
}

impl<'a, C, L, U, F> Map<'a, C, L, F>
where
    C: Cursor,
    L: Layout,
    F: FnMut(C::Item<'a>) -> U,
{
    #[must_use]
    pub fn collect<Out: FromArray<U>>(self) -> Out {
        collect_mapped_array(self.array, self.f)
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(10)]
    fn slice_writer_vec_collect_is_sound() {
        let len: usize = kani::any();
        kani::assume(len <= 6);
        let src = [10_u8, 20, 30, 40, 50, 60];
        let slice = &src[..len];

        let out: Vec<u16> = Vec::from_exact(len, |writer| {
            let ok = writer.write_mapped_slice(slice, |&x| u16::from(x) + 1);
            assert!(ok);
        });
        assert!(out.len() == len);
        let mut i = 0;
        while i < len {
            assert!(out[i] == u16::from(slice[i]) + 1);
            i += 1;
        }
    }
}
