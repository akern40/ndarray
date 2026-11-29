use core::fmt;
use nd_storage::RefRunAccess;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContiguousRun {
    offset: isize,
    len: usize,
}

impl ContiguousRun {
    #[must_use]
    pub const fn new(offset: isize, len: usize) -> Self {
        Self { offset, len }
    }

    #[must_use]
    pub const fn offset(&self) -> isize {
        self.offset
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

type RunIter<'a, S> = <<S as RefRunAccess>::Run<'a> as IntoIterator>::IntoIter;

struct ActiveRun<P> {
    position: P,
    remaining: usize,
}

pub struct PositionRunIter<'a, S: RefRunAccess, R> {
    storage: &'a S,
    zero_position: &'a S::Position,
    runs: R,
    active: Option<ActiveRun<S::Position>>,
    current: Option<RunIter<'a, S>>,
    remaining_elements: usize,
}

impl<'a, S, R> PositionRunIter<'a, S, R>
where
    S: RefRunAccess,
    R: Iterator<Item = ContiguousRun>,
{
    #[must_use]
    pub fn new(
        storage: &'a S,
        zero_position: &'a S::Position,
        runs: R,
        element_len: usize,
    ) -> Self {
        Self {
            storage,
            zero_position,
            runs,
            active: None,
            current: None,
            remaining_elements: element_len,
        }
    }

    fn next_run_iter(&mut self) -> Option<RunIter<'a, S>> {
        loop {
            if self
                .active
                .as_ref()
                .is_none_or(|active| active.remaining == 0)
            {
                let run = self.runs.next()?;
                if run.is_empty() {
                    continue;
                }
                let Some(position) = self.storage.displace(self.zero_position, run.offset()) else {
                    unreachable!()
                };
                self.active = Some(ActiveRun {
                    position,
                    remaining: run.len(),
                });
            }

            let storage = self.storage;
            let Some(active) = self.active.as_mut() else {
                unreachable!()
            };
            let Some(contiguous) = storage.run(&active.position, active.remaining) else {
                unreachable!()
            };
            let len = contiguous.len();
            if len == 0 {
                unreachable!()
            }
            let Some(len_offset) = isize::try_from(len).ok() else {
                unreachable!()
            };
            let Some(position) = storage.displace(&active.position, len_offset) else {
                unreachable!()
            };
            active.position = position;
            active.remaining = active.remaining.checked_sub(len)?;
            return Some(contiguous.into_iter());
        }
    }
}

impl<S: RefRunAccess, R> fmt::Debug for PositionRunIter<'_, S, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PositionRunIter").finish_non_exhaustive()
    }
}

impl<'a, S, R> Iterator for PositionRunIter<'a, S, R>
where
    S: RefRunAccess,
    R: Iterator<Item = ContiguousRun>,
{
    type Item = S::Ref<'a>;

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
            self.current = Some(self.next_run_iter()?);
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
        while let Some(run) = self.next_run_iter() {
            accum = run.fold(accum, &mut f);
        }
        accum
    }
}

impl<S, R> ExactSizeIterator for PositionRunIter<'_, S, R>
where
    S: RefRunAccess,
    R: Iterator<Item = ContiguousRun>,
{
    fn len(&self) -> usize {
        self.remaining_elements
    }
}
