use crate::Layout;

pub trait ReorderAxes: Ranked {
    type Reversed: Ranked<NDim = Self::NDim>;
    type Swapped: Ranked<NDim = Self::NDim>;
    type Permuted: Ranked<NDim = Self::NDim>;

    #[must_use]
    fn reverse_axes(self) -> Self::Reversed;

    #[must_use]
    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Swapped>;

    #[must_use]
    fn permute_axes(self, order: &[usize]) -> Option<Self::Permuted>;
}

pub trait InvertAxis: Layout {
    type Inverted: Layout;

    #[must_use]
    fn invert_axis(self, axis: usize) -> Option<(Self::Inverted, isize)>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisSlice {
    start: usize,
    end: Option<usize>,
    step: isize,
}

impl AxisSlice {
    #[must_use]
    pub const fn new(start: usize, end: Option<usize>, step: isize) -> Option<Self> {
        if step == 0 {
            return None;
        }
        if let Some(end) = end
            && start > end
        {
            return None;
        }
        Some(Self { start, end, step })
    }

    #[must_use]
    pub const fn full() -> Self {
        Self {
            start: 0,
            end: None,
            step: 1,
        }
    }

    #[must_use]
    pub const fn from(start: usize) -> Self {
        Self {
            start,
            end: None,
            step: 1,
        }
    }

    #[must_use]
    pub const fn range(start: usize, end: usize) -> Option<Self> {
        Self::new(start, Some(end), 1)
    }

    #[must_use]
    pub const fn step_by(self, step: isize) -> Option<Self> {
        Self::new(self.start, self.end, step)
    }

    #[must_use]
    pub const fn start(&self) -> usize {
        self.start
    }

    #[must_use]
    pub const fn end(&self) -> Option<usize> {
        self.end
    }

    #[must_use]
    pub const fn step(&self) -> isize {
        self.step
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SplitLayouts<L> {
    left: L,
    right: L,
    right_translation: isize,
}

impl<L> SplitLayouts<L> {
    #[must_use]
    pub const fn new(left: L, right: L, right_translation: isize) -> Self {
        Self {
            left,
            right,
            right_translation,
        }
    }

    #[must_use]
    pub const fn left(&self) -> &L {
        &self.left
    }

    #[must_use]
    pub const fn right(&self) -> &L {
        &self.right
    }

    #[must_use]
    pub const fn right_translation(&self) -> isize {
        self.right_translation
    }

    #[must_use]
    pub fn into_parts(self) -> (L, L, isize) {
        (self.left, self.right, self.right_translation)
    }
}

pub trait SliceAxis: Layout {
    type Sliced: Layout;

    #[must_use]
    fn slice_axis(self, axis: usize, slice: AxisSlice) -> Option<(Self::Sliced, isize)>;

    #[must_use]
    fn split_at(self, axis: usize, index: usize) -> Option<SplitLayouts<Self::Sliced>>;
}

pub trait SplitAxis: Layout {
    type Origins: Layout;
    type Body: Layout;

    #[must_use]
    fn split_axis(self, axis: usize) -> Option<(Self::Origins, Self::Body)>;
}

pub trait SelectAxis: Ranked {
    fn axis(self, index: usize) -> Option<AxisSelection<Self>>
    where
        Self: Sized,
    {
        (index < self.ndim()).then(|| AxisSelection::new(self, index))
    }
}

impl<T: Ranked> SelectAxis for T {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisSelection<T> {
    target: T,
    axis: usize,
}

impl<T> AxisSelection<T> {
    const fn new(target: T, axis: usize) -> Self {
        Self { target, axis }
    }

    #[must_use]
    pub const fn axis(&self) -> usize {
        self.axis
    }

    #[must_use]
    pub fn into_inner(self) -> T {
        self.target
    }
}

impl<T: InvertAxis> AxisSelection<T> {
    pub fn invert(self) -> Option<(T::Inverted, isize)> {
        self.target.invert_axis(self.axis)
    }
}

impl<T: SliceAxis> AxisSelection<T> {
    pub fn slice(self, slice: AxisSlice) -> Option<(T::Sliced, isize)> {
        self.target.slice_axis(self.axis, slice)
    }

    pub fn split_at(self, index: usize) -> Option<SplitLayouts<T::Sliced>> {
        self.target.split_at(self.axis, index)
    }
}

impl<T: SplitAxis> AxisSelection<T> {
    pub fn split(self) -> Option<(T::Origins, T::Body)> {
        self.target.split_axis(self.axis)
    }
}
