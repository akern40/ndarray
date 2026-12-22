use crate::{AxisRange, ConstRank, Layout, Ranked, RemoveShapeAxis, ResizeAxis, ShapeN};
#[cfg(feature = "alloc")]
use crate::{DynRank, ShapeDyn};

pub trait ReorderAxes: Layout {
    type Reordered: Layout<NDim = Self::NDim>;

    fn reverse_axes(self) -> Self::Reordered;

    fn swap_axes(self, first: usize, second: usize) -> Option<Self::Reordered>;

    fn permute_axes(self, order: &[usize]) -> Option<Self::Reordered>;
}

pub trait InvertAxis: Layout {
    type Inverted: Layout<NDim = Self::NDim>;

    fn invert_axis(self, axis: usize) -> Option<(Self::Inverted, isize)>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SplitLayouts<L> {
    left: L,
    right: L,
    right_translation: isize,
}

impl<L> SplitLayouts<L> {
    pub const fn new(left: L, right: L, right_translation: isize) -> Self {
        Self {
            left,
            right,
            right_translation,
        }
    }

    pub const fn left(&self) -> &L {
        &self.left
    }

    pub const fn right(&self) -> &L {
        &self.right
    }

    pub const fn right_translation(&self) -> isize {
        self.right_translation
    }

    pub fn into_parts(self) -> (L, L, isize) {
        (self.left, self.right, self.right_translation)
    }
}

pub trait SliceAxis: Layout {
    type Sliced: Layout<NDim = Self::NDim>;

    fn slice_axis(self, axis: usize, range: AxisRange) -> Option<(Self::Sliced, isize)>;
}

pub trait SplitAt: Layout {
    type Part: Layout<NDim = Self::NDim>;

    fn split_at(self, axis: usize, index: usize) -> Option<SplitLayouts<Self::Part>>;
}

pub unsafe trait StepAxis: Layout {
    type Stepped: Layout<NDim = Self::NDim>;

    fn step_axis(self, axis: usize, step: isize) -> Option<(Self::Stepped, isize)>;
}

pub trait SplitAxis: Layout {
    type Origins: Layout;
    type Body: Layout;

    fn split_axis(self, axis: usize) -> Option<(Self::Origins, Self::Body)>;
}

pub unsafe trait IndexAxis: Layout {
    type Indexed: Layout;

    fn index_axis(self, axis: usize, index: usize) -> Option<(Self::Indexed, isize)>;

    #[inline]
    fn axis_uniform_step(&self, _axis: usize) -> Option<(Self::Indexed, isize)> {
        None
    }
}

pub trait InsertAxis: Layout {
    type Inserted: Layout;

    fn insert_axis(self, axis: usize) -> Option<Self::Inserted>;
}

pub trait MergeAxes: Layout {
    type Merged: Layout;

    fn merge_axes(self, take: usize, into: usize) -> Option<Self::Merged>;
}

pub trait Reshape: Layout {
    type Reshaped<const M: usize>: Layout<NDim = ConstRank<M>>;

    fn reshape<const M: usize>(self, target: ShapeN<M>) -> Option<Self::Reshaped<M>>;
}

#[cfg(feature = "alloc")]
pub trait ReshapeDyn: Layout {
    type Reshaped: Layout<NDim = DynRank>;

    fn reshape_dyn(self, target: ShapeDyn) -> Option<Self::Reshaped>;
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

    pub const fn axis(&self) -> usize {
        self.axis
    }

    pub fn into_inner(self) -> T {
        self.target
    }
}

impl<T: SliceAxis> AxisSelection<T> {
    pub fn slice<R: Into<AxisRange>>(self, range: R) -> Option<(T::Sliced, isize)> {
        self.target.slice_axis(self.axis, range.into())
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

impl<T: IndexAxis> AxisSelection<T> {
    pub fn index(self, index: usize) -> Option<(T::Indexed, isize)> {
        self.target.index_axis(self.axis, index)
    }
}

impl<T: MergeAxes> AxisSelection<T> {
    pub fn merge_into(self, into: usize) -> Option<T::Merged> {
        self.target.merge_axes(self.axis, into)
    }
}

impl<T: ResizeAxis> AxisSelection<T> {
    pub fn resize(self, len: usize) -> Option<T> {
        self.target.resize_axis(self.axis, len)
    }
}

impl<T: RemoveShapeAxis> AxisSelection<T> {
    pub fn remove(self) -> Option<T::Removed> {
        self.target.remove_axis(self.axis)
    }
}
