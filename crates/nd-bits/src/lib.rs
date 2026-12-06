#![no_std]

use core::fmt;
use core::marker::PhantomData;
use core::ptr::NonNull;

use nd_storage::{CursorStorage, RawCursor, Storage};

pub trait BitWord: Copy + Eq + fmt::Debug {
    const BITS: usize;

    fn test_bit(self, bit: usize) -> bool;
}

macro_rules! impl_bit_word {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl BitWord for $ty {
                const BITS: usize = <$ty>::BITS as usize;

                #[inline]
                fn test_bit(self, bit: usize) -> bool {
                    ((self >> bit) & 1) != 0
                }
            }
        )+
    };
}

impl_bit_word!(u8, u16, u32, u64, usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitSlice<'a, W: BitWord = usize> {
    words: &'a [W],
    bit_offset: usize,
    bit_len: usize,
}

impl<'a, W: BitWord> BitSlice<'a, W> {
    #[must_use]
    pub fn new(words: &'a [W], bit_len: usize) -> Option<Self> {
        Self::from_offset(words, 0, bit_len)
    }

    #[must_use]
    pub fn from_offset(words: &'a [W], bit_offset: usize, bit_len: usize) -> Option<Self> {
        if W::BITS == 0 {
            return None;
        }
        let max_bits = words.len().checked_mul(W::BITS)?;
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
    pub const fn words(&self) -> &'a [W] {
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
        let word = *self.words.get(bit / W::BITS)?;
        Some(word.test_bit(bit % W::BITS))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BitCursor<'a, W: BitWord = usize> {
    words: NonNull<W>,
    bit_index: usize,
    _marker: PhantomData<&'a [W]>,
}

impl<W: BitWord> RawCursor for BitCursor<'_, W> {
    type Item = bool;

    #[inline]
    unsafe fn advance(&mut self, stride: isize) {
        self.bit_index = self.bit_index.wrapping_add_signed(stride);
    }

    #[inline]
    unsafe fn read(&self) -> bool {
        let word_idx = self.bit_index / W::BITS;
        let bit_in_word = self.bit_index % W::BITS;
        let word_ptr = unsafe { self.words.add(word_idx) };
        let word = unsafe { *word_ptr.as_ref() };
        word.test_bit(bit_in_word)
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

impl<W: BitWord> Storage for BitSlice<'_, W> {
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

unsafe impl<W: BitWord> CursorStorage for BitSlice<'_, W> {
    type Cursor<'a>
        = BitCursor<'a, W>
    where
        Self: 'a;

    #[inline]
    fn cursor_len(&self) -> usize {
        self.bit_len
    }

    #[inline]
    unsafe fn cursor_at(&self, pos: usize) -> Self::Cursor<'_> {
        BitCursor {
            words: NonNull::from(self.words).cast::<W>(),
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
        let word: usize = kani::any();
        let words = [word];
        let bit_offset: usize = kani::any();
        kani::assume(bit_offset <= usize::BITS as usize - 4);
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
