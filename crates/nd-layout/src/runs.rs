use crate::{Shape, ShapeN};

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

pub trait UnorderedRuns: crate::Layout {
    type Runs<'a>: Iterator<Item = ContiguousRun>
    where
        Self: 'a;

    fn unordered_runs(&self) -> Option<Self::Runs<'_>>;
}

#[derive(Debug, Clone, Copy)]
struct RunAxis {
    len: usize,
    stride: isize,
    span: isize,
}

impl RunAxis {
    const EMPTY: Self = Self {
        len: 0,
        stride: 0,
        span: 0,
    };

    fn new(len: usize, stride: isize) -> Option<Self> {
        let len_isize = isize::try_from(len).ok()?;
        let span = len_isize.checked_mul(stride)?;
        Some(Self { len, stride, span })
    }
}

#[derive(Debug, Clone)]
pub struct UnitStrideRuns<const N: usize> {
    axes: [RunAxis; N],
    active: usize,
    positions: [usize; N],
    current_offset: isize,
    remaining_runs: usize,
    run_len: usize,
    element_len: usize,
}

fn memory_order_axes<const N: usize>(
    shape: ShapeN<N>,
    strides: [isize; N],
) -> Option<([RunAxis; N], usize)> {
    let mut axes = [RunAxis::EMPTY; N];
    let mut count = 0_usize;
    for axis_index in 0..N {
        let axis_len = shape.as_array().get(axis_index).copied()?;
        let stride = strides.get(axis_index).copied()?;
        if axis_len <= 1 {
            continue;
        }
        if stride <= 0 {
            return None;
        }
        let run_axis = RunAxis::new(axis_len, stride)?;
        *axes.get_mut(count)? = run_axis;
        count = count.checked_add(1)?;
    }

    for sorted_index in 1..count {
        let mut inner_index = sorted_index;
        while inner_index > 0 {
            let inner = axes.get(inner_index).copied()?;
            let previous = axes.get(inner_index - 1).copied()?;
            if inner.stride >= previous.stride {
                break;
            }
            axes.swap(inner_index, inner_index - 1);
            inner_index -= 1;
        }
    }

    Some((axes, count))
}

fn coalesce_axes<const N: usize>(
    axes: [RunAxis; N],
    count: usize,
) -> Option<([RunAxis; N], usize)> {
    let mut coalesced = [RunAxis::EMPTY; N];
    let mut active = 0_usize;
    let mut current = axes.first().copied()?;
    for index in 1..count {
        let next = axes.get(index).copied()?;
        let current_len = isize::try_from(current.len).ok()?;
        let boundary = current_len.checked_mul(current.stride)?;
        if next.stride == boundary {
            let merged_len = current.len.checked_mul(next.len)?;
            current = RunAxis::new(merged_len, current.stride)?;
        } else {
            *coalesced.get_mut(active)? = current;
            active = active.checked_add(1)?;
            current = next;
        }
    }
    *coalesced.get_mut(active)? = current;
    active = active.checked_add(1)?;
    Some((coalesced, active))
}

fn advancement_overflows<const N: usize>(axes: &[RunAxis; N], active: usize) -> bool {
    let mut total = 0_isize;
    for index in 0..active {
        let Some(run_axis) = axes.get(index) else {
            return true;
        };
        let Some(next_total) = total.checked_add(run_axis.span) else {
            return true;
        };
        total = next_total;
    }
    false
}

impl<const N: usize> UnitStrideRuns<N> {
    #[must_use]
    pub fn new(shape: ShapeN<N>, strides: [isize; N]) -> Option<Self> {
        let element_len = shape.size()?;
        if element_len == 0 {
            return Some(Self {
                axes: [RunAxis::EMPTY; N],
                active: 0,
                positions: [0; N],
                current_offset: 0,
                remaining_runs: 0,
                run_len: 0,
                element_len,
            });
        }

        let (axes, count) = memory_order_axes(shape, strides)?;
        if count == 0 {
            return Some(Self {
                axes,
                active: 0,
                positions: [0; N],
                current_offset: 0,
                remaining_runs: 1,
                run_len: 1,
                element_len,
            });
        }

        if axes.first().copied()?.stride != 1 {
            return None;
        }
        let (coalesced, active) = coalesce_axes(axes, count)?;
        if advancement_overflows(&coalesced, active) {
            return None;
        }

        let first = coalesced.first().copied()?;
        let run_len = first.len;
        if run_len == 0 || element_len % run_len != 0 {
            return None;
        }
        let remaining_runs = element_len.checked_div(run_len)?;

        Some(Self {
            axes: coalesced,
            active,
            positions: [0; N],
            current_offset: 0,
            remaining_runs,
            run_len,
            element_len,
        })
    }

    #[must_use]
    pub const fn run_len(&self) -> usize {
        self.run_len
    }

    #[must_use]
    pub const fn element_len(&self) -> usize {
        self.element_len
    }

    fn advance_outer(&mut self) -> bool {
        for axis_index in 1..self.active {
            let Some(run_axis) = self.axes.get(axis_index).copied() else {
                unreachable!()
            };
            let Some(position) = self.positions.get_mut(axis_index) else {
                unreachable!()
            };
            let Some(incremented) = (*position).checked_add(1) else {
                unreachable!()
            };
            *position = incremented;
            let Some(offset) = self.current_offset.checked_add(run_axis.stride) else {
                unreachable!()
            };
            self.current_offset = offset;
            if *position < run_axis.len {
                return true;
            }
            let Some(offset) = self.current_offset.checked_sub(run_axis.span) else {
                unreachable!()
            };
            self.current_offset = offset;
            *position = 0;
        }
        false
    }
}

impl<const N: usize> Iterator for UnitStrideRuns<N> {
    type Item = ContiguousRun;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining_runs == 0 {
            return None;
        }
        let run = ContiguousRun::new(self.current_offset, self.run_len);
        self.remaining_runs = self.remaining_runs.checked_sub(1)?;
        if self.remaining_runs != 0 && !self.advance_outer() {
            unreachable!()
        }
        Some(run)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining_runs, Some(self.remaining_runs))
    }
}

impl<const N: usize> ExactSizeIterator for UnitStrideRuns<N> {
    fn len(&self) -> usize {
        self.remaining_runs
    }
}
