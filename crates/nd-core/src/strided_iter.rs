use core::fmt;
use core::slice;

use nd_layout::{IndexSpace, Layout, MemoryRuns, Shape, StridedLayoutN, StridedOffsets};

pub struct StridedIter<'a, T, const N: usize> {
    inner: StridedIterInner<'a, T, N>,
}

enum StridedIterInner<'a, T, const N: usize> {
    Runs(RunIter<'a, T, N>),
    Positional(PositionalIter<'a, T, N>),
}

struct RunIter<'a, T, const N: usize> {
    data: &'a [T],
    zero_position: usize,
    runs: MemoryRuns<N>,
    current: Option<slice::Iter<'a, T>>,
    remaining_elements: usize,
}

struct PositionalIter<'a, T, const N: usize> {
    data: &'a [T],
    offsets: StridedOffsets<N>,
    zero_position: usize,
    remaining_elements: usize,
}

impl<'a, T, const N: usize> StridedIter<'a, T, N> {
    pub(crate) fn new(data: &'a [T], layout: &StridedLayoutN<N>, zero_position: usize) -> Self {
        let Some(element_len) = layout.shape().size() else {
            unreachable!()
        };
        if let Some(runs) = layout.memory_runs() {
            return Self {
                inner: StridedIterInner::Runs(RunIter {
                    data,
                    zero_position,
                    runs,
                    current: None,
                    remaining_elements: element_len,
                }),
            };
        }
        Self {
            inner: StridedIterInner::Positional(PositionalIter {
                data,
                offsets: layout.offsets(),
                zero_position,
                remaining_elements: element_len,
            }),
        }
    }
}

impl<T, const N: usize> fmt::Debug for StridedIter<'_, T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StridedIter").finish_non_exhaustive()
    }
}

fn displace_origin(origin: usize, offset: isize) -> Option<usize> {
    if offset >= 0 {
        origin.checked_add(usize::try_from(offset).ok()?)
    } else {
        origin.checked_sub(offset.unsigned_abs())
    }
}

impl<'a, T, const N: usize> RunIter<'a, T, N> {
    fn next_slice(&mut self) -> Option<slice::Iter<'a, T>> {
        let run = self.runs.next()?;
        let Some(start) = displace_origin(self.zero_position, run.offset()) else {
            unreachable!()
        };
        let Some(end) = start.checked_add(run.len()) else {
            unreachable!()
        };
        let Some(slice) = self.data.get(start..end) else {
            unreachable!()
        };
        Some(slice.iter())
    }
}

impl<'a, T, const N: usize> Iterator for RunIter<'a, T, N> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining_elements == 0 {
            return None;
        }
        loop {
            if let Some(current) = self.current.as_mut()
                && let Some(value) = current.next()
            {
                self.remaining_elements = self.remaining_elements.checked_sub(1)?;
                return Some(value);
            }
            self.current = None;
            self.current = Some(self.next_slice()?);
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining_elements, Some(self.remaining_elements))
    }

    fn fold<Acc, G>(mut self, init: Acc, mut f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        let mut accum = init;
        if let Some(current) = self.current.take() {
            accum = current.fold(accum, &mut f);
        }
        while let Some(run) = self.next_slice() {
            accum = run.fold(accum, &mut f);
        }
        accum
    }
}

impl<'a, T, const N: usize> Iterator for PositionalIter<'a, T, N> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining_elements == 0 {
            return None;
        }
        let Some(offset) = self.offsets.next() else {
            unreachable!()
        };
        let Some(position) = displace_origin(self.zero_position, offset) else {
            unreachable!()
        };
        let Some(value) = self.data.get(position) else {
            unreachable!()
        };
        self.remaining_elements = self.remaining_elements.checked_sub(1)?;
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining_elements, Some(self.remaining_elements))
    }

    fn fold<Acc, G>(self, init: Acc, mut f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        let data = self.data;
        let zero_position = self.zero_position;
        self.offsets.fold(init, |accum, offset| {
            let Some(position) = displace_origin(zero_position, offset) else {
                unreachable!()
            };
            let Some(value) = data.get(position) else {
                unreachable!()
            };
            f(accum, value)
        })
    }
}

impl<'a, T, const N: usize> Iterator for StridedIter<'a, T, N> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            StridedIterInner::Runs(iter) => iter.next(),
            StridedIterInner::Positional(iter) => iter.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.inner {
            StridedIterInner::Runs(iter) => iter.size_hint(),
            StridedIterInner::Positional(iter) => iter.size_hint(),
        }
    }

    fn fold<Acc, G>(self, init: Acc, f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        match self.inner {
            StridedIterInner::Runs(iter) => iter.fold(init, f),
            StridedIterInner::Positional(iter) => iter.fold(init, f),
        }
    }
}

impl<T, const N: usize> ExactSizeIterator for StridedIter<'_, T, N> {
    fn len(&self) -> usize {
        self.size_hint().0
    }
}
