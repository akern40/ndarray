use nd_layout::{IndexSpace, Shape};

use crate::{Strided, StridedLayoutN};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryRun {
    offset: isize,
    len: usize,
}

impl MemoryRun {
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
pub struct MemoryRuns<const N: usize> {
    axes: [RunAxis; N],
    active: usize,
    positions: [usize; N],
    current_offset: isize,
    remaining_runs: usize,
    run_len: usize,
}

fn memory_order_axes<const N: usize>(
    shape: &[usize; N],
    strides: &[isize; N],
) -> Option<([RunAxis; N], usize, isize)> {
    let mut axes = [RunAxis::EMPTY; N];
    let mut count = 0_usize;
    let mut base_offset = 0_isize;

    for axis_index in 0..N {
        let len = shape.get(axis_index).copied()?;
        if len <= 1 {
            continue;
        }
        let stride = strides.get(axis_index).copied()?;
        if stride == 0 {
            return None;
        }

        let effective_stride = if stride < 0 {
            let steps = isize::try_from(len.checked_sub(1)?).ok()?;
            let adjustment = steps.checked_mul(stride)?;
            base_offset = base_offset.checked_add(adjustment)?;
            stride.checked_neg()?
        } else {
            stride
        };

        let run_axis = RunAxis::new(len, effective_stride)?;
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

    Some((axes, count, base_offset))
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

impl<const N: usize> MemoryRuns<N> {
    pub(crate) fn new(layout: &StridedLayoutN<N>) -> Option<Self> {
        let element_len = layout.shape().size()?;
        if element_len == 0 {
            return None;
        }

        let (axes, count, base_offset) =
            memory_order_axes(layout.shape().as_array(), layout.strides().as_array())?;
        if count == 0 {
            return Some(Self {
                axes,
                active: 0,
                positions: [0; N],
                current_offset: base_offset,
                remaining_runs: 1,
                run_len: 1,
            });
        }
        if axes.first().copied()?.stride != 1 {
            return None;
        }

        let (axes, active) = coalesce_axes(axes, count)?;
        let first = axes.first().copied()?;
        let run_len = first.len;
        if run_len == 0 || !element_len.is_multiple_of(run_len) {
            return None;
        }
        let remaining_runs = element_len.checked_div(run_len)?;

        Some(Self {
            axes,
            active,
            positions: [0; N],
            current_offset: base_offset,
            remaining_runs,
            run_len,
        })
    }

    fn advance_outer(&mut self) -> bool {
        for axis_index in 1..self.active {
            let Some(axis) = self.axes.get(axis_index).copied() else {
                unreachable!()
            };
            let Some(position) = self.positions.get_mut(axis_index) else {
                unreachable!()
            };
            let Some(incremented) = position.checked_add(1) else {
                unreachable!()
            };
            *position = incremented;
            let Some(offset) = self.current_offset.checked_add(axis.stride) else {
                unreachable!()
            };
            self.current_offset = offset;
            if *position < axis.len {
                return true;
            }
            let Some(offset) = self.current_offset.checked_sub(axis.span) else {
                unreachable!()
            };
            self.current_offset = offset;
            *position = 0;
        }
        false
    }
}

impl<const N: usize> Iterator for MemoryRuns<N> {
    type Item = MemoryRun;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining_runs == 0 {
            return None;
        }
        let run = MemoryRun::new(self.current_offset, self.run_len);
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

impl<const N: usize> ExactSizeIterator for MemoryRuns<N> {
    fn len(&self) -> usize {
        self.remaining_runs
    }
}
