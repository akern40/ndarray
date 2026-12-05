use alloc::vec;
use alloc::vec::Vec;
use nd_layout::{Ranked, Shape, Strided, Strides};

const INLINE_CAP: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanAxis {
    len: usize,
    stride: isize,
}

impl PlanAxis {
    #[must_use]
    pub const fn new(len: usize, stride: isize) -> Self {
        Self { len, stride }
    }

    #[must_use]
    pub const fn len(self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub const fn stride(self) -> isize {
        self.stride
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PlanAxes {
    Inline {
        buf: [PlanAxis; INLINE_CAP],
        len: usize,
    },
    Heap(Vec<PlanAxis>),
}

impl PlanAxes {
    fn new(capacity: usize) -> Self {
        if capacity <= INLINE_CAP {
            Self::Inline {
                buf: [PlanAxis::new(0, 0); INLINE_CAP],
                len: 0,
            }
        } else {
            Self::Heap(Vec::with_capacity(capacity))
        }
    }

    fn push(&mut self, axis: PlanAxis) {
        match self {
            Self::Inline { buf, len } => {
                if let Some(slot) = buf.get_mut(*len) {
                    *slot = axis;
                    *len += 1;
                } else {
                    let mut heap = Vec::with_capacity(INLINE_CAP + 1);
                    if let Some(prefix) = buf.get(..*len) {
                        heap.extend_from_slice(prefix);
                    }
                    heap.push(axis);
                    *self = Self::Heap(heap);
                }
            }
            Self::Heap(vec) => vec.push(axis),
        }
    }

    fn as_slice(&self) -> &[PlanAxis] {
        match self {
            Self::Inline { buf, len } => buf.get(..*len).unwrap_or(&[]),
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [PlanAxis] {
        match self {
            Self::Inline { buf, len } => buf.get_mut(..*len).unwrap_or(&mut []),
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }

    fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Inline { len, .. } => {
                if new_len < *len {
                    *len = new_len;
                }
            }
            Self::Heap(vec) => vec.truncate(new_len),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(vec) => vec.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StridedPlan {
    base_offset: isize,
    axes: PlanAxes,
}

impl StridedPlan {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            base_offset: 0,
            axes: PlanAxes::new(0),
        }
    }

    #[must_use]
    pub fn unordered<L: Strided>(layout: &L) -> Option<Self> {
        let shape = layout.shape();
        let strides = layout.strides();
        let ndim = shape.ndim();

        for i in 0..ndim {
            if shape.axis_len(i)? == 0 {
                return Some(Self::empty());
            }
        }

        let mut base_offset = 0isize;
        let mut axes = PlanAxes::new(ndim);

        for i in 0..ndim {
            let len = shape.axis_len(i)?;
            let stride = strides.axis_stride(i)?;
            if len == 1 {
                continue;
            }
            if stride < 0 {
                let steps = isize::try_from(len - 1).ok()?;
                let shift = steps.checked_mul(stride)?;
                base_offset = base_offset.checked_add(shift)?;
                let pos_stride = stride.checked_neg()?;
                axes.push(PlanAxis::new(len, pos_stride));
            } else {
                axes.push(PlanAxis::new(len, stride));
            }
        }

        if axes.is_empty() {
            axes.push(PlanAxis::new(1, 1));
            return Some(Self { base_offset, axes });
        }

        axes.as_mut_slice()
            .sort_unstable_by_key(|a| (a.stride == 0, a.stride));
        coalesce_axes(&mut axes);

        Some(Self { base_offset, axes })
    }

    #[must_use]
    pub fn ordered<L: Strided>(layout: &L) -> Option<Self> {
        let shape = layout.shape();
        let strides = layout.strides();
        let ndim = shape.ndim();

        for i in 0..ndim {
            if shape.axis_len(i)? == 0 {
                return Some(Self::empty());
            }
        }

        let mut axes = PlanAxes::new(ndim);

        for i in (0..ndim).rev() {
            let len = shape.axis_len(i)?;
            let stride = strides.axis_stride(i)?;
            if len == 1 {
                continue;
            }
            axes.push(PlanAxis::new(len, stride));
        }

        if axes.is_empty() {
            axes.push(PlanAxis::new(1, 1));
            return Some(Self {
                base_offset: 0,
                axes,
            });
        }

        coalesce_axes(&mut axes);

        Some(Self {
            base_offset: 0,
            axes,
        })
    }

    #[must_use]
    pub const fn base_offset(&self) -> isize {
        self.base_offset
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.axes.is_empty()
    }

    #[must_use]
    pub fn ndim(&self) -> usize {
        self.axes.len()
    }

    #[must_use]
    pub fn inner(&self) -> Option<PlanAxis> {
        self.axes.as_slice().first().copied()
    }

    #[must_use]
    pub fn outer(&self) -> &[PlanAxis] {
        match self.axes.as_slice().split_first() {
            Some((_, rest)) => rest,
            None => &[],
        }
    }

    #[must_use]
    pub fn axes(&self) -> &[PlanAxis] {
        self.axes.as_slice()
    }

    #[must_use]
    pub fn offsets(&self) -> StridedPlanOffsets<'_> {
        StridedPlanOffsets::new(self)
    }
}

fn coalesce_axes(axes: &mut PlanAxes) {
    let slice = axes.as_mut_slice();
    if slice.len() <= 1 {
        return;
    }

    let mut write = 0usize;
    for read in 1..slice.len() {
        let Some(&prev) = slice.get(write) else {
            break;
        };
        let Some(&next) = slice.get(read) else {
            break;
        };
        let expected = isize::try_from(prev.len)
            .ok()
            .and_then(|n| n.checked_mul(prev.stride));
        if expected == Some(next.stride)
            && let Some(combined_len) = prev.len.checked_mul(next.len)
        {
            if let Some(slot) = slice.get_mut(write) {
                *slot = PlanAxis::new(combined_len, prev.stride);
            }
        } else {
            write += 1;
            if let Some(slot) = slice.get_mut(write) {
                *slot = next;
            }
        }
    }
    axes.truncate(write + 1);
}

#[derive(Clone, Debug)]
enum OuterCoords {
    Inline {
        buf: [usize; INLINE_CAP],
        len: usize,
    },
    Heap(Vec<usize>),
}

impl OuterCoords {
    fn zeros(len: usize) -> Self {
        if len <= INLINE_CAP {
            Self::Inline {
                buf: [0; INLINE_CAP],
                len,
            }
        } else {
            Self::Heap(vec![0; len])
        }
    }

    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline { buf, len } => buf.get(..*len).unwrap_or(&[]),
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [usize] {
        match self {
            Self::Inline { buf, len } => buf.get_mut(..*len).unwrap_or(&mut []),
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct StridedPlanOffsets<'a> {
    plan: &'a StridedPlan,
    outer_coords: OuterCoords,
    outer_offset: isize,
    inner_idx: usize,
    done: bool,
}

impl<'a> StridedPlanOffsets<'a> {
    fn new(plan: &'a StridedPlan) -> Self {
        let done = plan.is_empty();
        Self {
            plan,
            outer_coords: OuterCoords::zeros(plan.outer().len()),
            outer_offset: plan.base_offset(),
            inner_idx: 0,
            done,
        }
    }

    fn advance_outer(&mut self) -> bool {
        let outer = self.plan.outer();
        let coords = self.outer_coords.as_mut_slice();
        for (coord, axis) in coords.iter_mut().zip(outer.iter()) {
            *coord += 1;
            if *coord < axis.len {
                self.recompute_outer_offset();
                return true;
            }
            *coord = 0;
        }
        false
    }

    fn recompute_outer_offset(&mut self) {
        let mut offset = self.plan.base_offset();
        for (&coord, axis) in self
            .outer_coords
            .as_slice()
            .iter()
            .zip(self.plan.outer().iter())
        {
            if let Ok(c) = isize::try_from(coord)
                && let Some(delta) = c.checked_mul(axis.stride)
                && let Some(next) = offset.checked_add(delta)
            {
                offset = next;
            }
        }
        self.outer_offset = offset;
    }
}

impl Iterator for StridedPlanOffsets<'_> {
    type Item = isize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let inner = self.plan.inner()?;
        let step = isize::try_from(self.inner_idx).ok()?;
        let offset = self
            .outer_offset
            .checked_add(step.checked_mul(inner.stride)?)?;

        self.inner_idx += 1;
        if self.inner_idx == inner.len {
            self.inner_idx = 0;
            if !self.advance_outer() {
                self.done = true;
            }
        }

        Some(offset)
    }
}
