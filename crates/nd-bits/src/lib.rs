#![no_std]

use core::marker::PhantomData;

use nd_storage::{CursorStorage, RawCursor, Storage};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitSlice<'a> {
    words: &'a [u64],
    bit_offset: usize,
    bit_len: usize,
}

impl<'a> BitSlice<'a> {
    #[must_use]
    pub fn new(words: &'a [u64], bit_len: usize) -> Option<Self> {
        Self::from_offset(words, 0, bit_len)
    }

    #[must_use]
    pub fn from_offset(words: &'a [u64], bit_offset: usize, bit_len: usize) -> Option<Self> {
        let max_bits = words.len().checked_mul(64)?;
        let end = bit_offset.checked_add(bit_len)?;
        (end <= max_bits).then_some(Self {
            words,
            bit_offset,
            bit_len,
        })
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.bit_len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bit_len == 0
    }

    #[must_use]
    pub const fn words(&self) -> &'a [u64] {
        self.words
    }

    #[must_use]
    pub const fn bit_offset(&self) -> usize {
        self.bit_offset
    }

    #[must_use]
    pub fn get(&self, index: usize) -> Option<bool> {
        if index >= self.bit_len {
            return None;
        }
        let bit = self.bit_offset + index;
        let word = *self.words.get(bit >> 6)?;
        Some(((word >> (bit & 63)) & 1) != 0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BitCursor<'a> {
    words: *const u64,
    bit_index: usize,
    _marker: PhantomData<&'a [u64]>,
}

unsafe impl RawCursor for BitCursor<'_> {
    type Item = bool;

    #[inline]
    unsafe fn advance(&mut self, stride: isize) {
        self.bit_index = self.bit_index.wrapping_add_signed(stride);
    }

    #[inline]
    unsafe fn read(&self) -> bool {
        let word_idx = self.bit_index >> 6;
        let bit_in_word = self.bit_index & 63;
        let word_ptr = unsafe { self.words.add(word_idx) };
        let word = unsafe { *word_ptr };
        ((word >> bit_in_word) & 1) != 0
    }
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

impl Storage for BitSlice<'_> {
    type Elem = bool;
    type Position = usize;

    #[inline]
    fn displace(&self, position: &Self::Position, offset: isize) -> Option<Self::Position> {
        displace_index(*position, offset, self.bit_len)
    }

    #[inline]
    fn contains_position(&self, position: &Self::Position) -> bool {
        *position < self.bit_len
    }
}

unsafe impl CursorStorage for BitSlice<'_> {
    type Cursor<'a>
        = BitCursor<'a>
    where
        Self: 'a;

    #[inline]
    fn cursor_len(&self) -> usize {
        self.bit_len
    }

    #[inline]
    unsafe fn cursor_at(&self, pos: usize) -> Self::Cursor<'_> {
        BitCursor {
            words: self.words.as_ptr(),
            bit_index: self.bit_offset + pos,
            _marker: PhantomData,
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn bit_cursor_fold_run_is_sound() {
        let word: u64 = kani::any();
        let words = [word];
        let bit_offset: usize = kani::any();
        kani::assume(bit_offset <= 60);
        let bit_len: usize = kani::any();
        kani::assume(bit_len <= 4);
        let Some(bits) = BitSlice::from_offset(&words, bit_offset, bit_len) else {
            return;
        };

        let start: usize = kani::any();
        kani::assume(start < bit_len);
        let run_len: usize = kani::any();
        kani::assume((1..=bit_len).contains(&run_len));
        let stride: isize = kani::any();
        kani::assume((-2..=2).contains(&stride));

        let end = start.cast_signed() + (run_len - 1).cast_signed() * stride;
        if end < 0 || end >= bit_len.cast_signed() {
            return;
        }

        let cursor = unsafe { bits.cursor_at(start) };
        let ones =
            unsafe { cursor.fold_run(run_len, stride, 0_usize, |acc, b| acc + usize::from(b)) };
        assert!(ones <= run_len);
    }
}
