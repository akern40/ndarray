use crate::Layout;

pub trait ReorderAxes: Layout + Ranked {
    type Reordered: Layout + Ranked<NDim = Self::NDim>;

    #[must_use]
    fn reverse_axes(self) -> Self::Reordered;

    #[must_use]
    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered>;

    #[must_use]
    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered>;
}

pub trait InvertAxis: Layout + Ranked {
    type Inverted: Layout + Ranked<NDim = Self::NDim>;

    #[must_use]
    fn invert_axis(self, axis: usize) -> Option<(Self::Inverted, isize)>;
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

pub trait SliceAxis<S>: Layout + Ranked {
    type Sliced: Layout + Ranked<NDim = Self::NDim>;

    #[must_use]
    fn slice_axis(self, axis: usize, slice: S) -> Option<(Self::Sliced, isize)>;
}

pub trait SplitAt: Layout + Ranked {
    type Part: Layout + Ranked<NDim = Self::NDim>;

    #[must_use]
    fn split_at(self, axis: usize, index: usize) -> Option<SplitLayouts<Self::Part>>;
}

pub trait StepAxis: Layout + Ranked {
    type Stepped: Layout + Ranked<NDim = Self::NDim>;

    #[must_use]
    fn step_axis(self, axis: usize, step: isize) -> Option<(Self::Stepped, isize)>;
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

    pub fn slice<S>(self, slice: S) -> Option<(T::Sliced, isize)>
    where
        T: SliceAxis<S>,
    {
        self.target.slice_axis(self.axis, slice)
    }
}

impl<T: InvertAxis> AxisSelection<T> {
    pub fn invert(self) -> Option<(T::Inverted, isize)> {
        self.target.invert_axis(self.axis)
    }
}

impl<T: SplitAt> AxisSelection<T> {
    pub fn split_at(self, index: usize) -> Option<SplitLayouts<T::Part>> {
        self.target.split_at(self.axis, index)
    }
}

impl<T: StepAxis> AxisSelection<T> {
    pub fn step(self, step: isize) -> Option<(T::Stepped, isize)> {
        self.target.step_axis(self.axis, step)
    }
}

impl<T: SplitAxis> AxisSelection<T> {
    pub fn split(self) -> Option<(T::Origins, T::Body)> {
        self.target.split_axis(self.axis)
    }
}
