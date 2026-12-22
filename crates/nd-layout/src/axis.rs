use crate::{
    AxisRange, ConstRank, InBounds, InBoundsTiles, LaneLayout, Layout, Ranked, RemoveShapeAxis,
    ResizeAxis, ShapeN, Translate,
};
#[cfg(feature = "alloc")]
use crate::{DynRank, ShapeDyn};

pub type InBoundsPair<P, L, R> = (InBounds<P, L>, InBounds<P, R>);

pub trait ReorderAxes: Layout + Sized {
    type Reordered: Layout<NDim = Self::NDim>;

    fn reverse_axes<P: Translate>(this: InBounds<P, Self>) -> Option<InBounds<P, Self::Reordered>>;

    fn swap_axes<P: Translate>(
        this: InBounds<P, Self>,
        first: usize,
        second: usize,
    ) -> Option<InBounds<P, Self::Reordered>>;

    fn permute_axes<P: Translate>(
        this: InBounds<P, Self>,
        order: &[usize],
    ) -> Option<InBounds<P, Self::Reordered>>;
}

pub trait InvertAxis: Layout + Sized {
    type Inverted: Layout<NDim = Self::NDim>;

    fn invert_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
    ) -> Option<InBounds<P, Self::Inverted>>;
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

pub trait SliceAxis: Layout + Sized {
    type Sliced: Layout<NDim = Self::NDim>;

    fn slice_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        range: AxisRange,
    ) -> Option<InBounds<P, Self::Sliced>>;
}

pub trait SplitAt: Layout + Sized {
    type Part: Layout<NDim = Self::NDim>;

    fn split_at<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        index: usize,
    ) -> Option<InBoundsPair<P, Self::Part, Self::Part>>;
}

pub trait StepAxis: Layout + Sized {
    type Stepped: Layout<NDim = Self::NDim>;

    fn step_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        step: isize,
    ) -> Option<InBounds<P, Self::Stepped>>;
}

pub trait SplitAxis: Layout + Sized {
    type Origins: Layout;
    type Body: Layout;

    fn split_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
    ) -> Option<InBoundsPair<P, Self::Origins, Self::Body>>;
}

pub trait IndexAxis: Layout + Sized {
    type Indexed: Layout;

    fn index_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
        index: usize,
    ) -> Option<InBounds<P, Self::Indexed>>;

    #[inline]
    fn axis_plan<P: Translate>(
        _this: &InBounds<P, Self>,
        _axis: usize,
    ) -> Option<InBoundsTiles<P, LaneLayout, Self::Indexed>> {
        None
    }
}

pub trait InsertAxis: Layout + Sized {
    type Inserted: Layout;

    fn insert_axis<P: Translate>(
        this: InBounds<P, Self>,
        axis: usize,
    ) -> Option<InBounds<P, Self::Inserted>>;
}

pub trait MergeAxes: Layout + Sized {
    type Merged: Layout;

    fn merge_axes<P: Translate>(
        this: InBounds<P, Self>,
        take: usize,
        into: usize,
    ) -> Option<InBounds<P, Self::Merged>>;
}

pub trait Reshape: Layout + Sized {
    type Reshaped<const M: usize>: Layout<NDim = ConstRank<M>>;

    fn reshape<P: Translate, const M: usize>(
        this: InBounds<P, Self>,
        target: ShapeN<M>,
    ) -> Option<InBounds<P, Self::Reshaped<M>>>;
}

#[cfg(feature = "alloc")]
pub trait ReshapeDyn: Layout + Sized {
    type Reshaped: Layout<NDim = DynRank>;

    fn reshape_dyn<P: Translate>(
        this: InBounds<P, Self>,
        target: ShapeDyn,
    ) -> Option<InBounds<P, Self::Reshaped>>;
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

impl<P: Translate, T: SliceAxis> AxisSelection<InBounds<P, T>> {
    pub fn slice<R: Into<AxisRange>>(self, range: R) -> Option<InBounds<P, T::Sliced>> {
        T::slice_axis(self.target, self.axis, range.into())
    }
}

impl<P: Translate, T: InvertAxis> AxisSelection<InBounds<P, T>> {
    pub fn invert(self) -> Option<InBounds<P, T::Inverted>> {
        T::invert_axis(self.target, self.axis)
    }
}

impl<P: Translate, T: StepAxis> AxisSelection<InBounds<P, T>> {
    pub fn step(self, step: isize) -> Option<InBounds<P, T::Stepped>> {
        T::step_axis(self.target, self.axis, step)
    }
}

impl<P: Translate, T: IndexAxis> AxisSelection<InBounds<P, T>> {
    pub fn index(self, index: usize) -> Option<InBounds<P, T::Indexed>> {
        T::index_axis(self.target, self.axis, index)
    }
}

impl<P: Translate, T: MergeAxes> AxisSelection<InBounds<P, T>> {
    pub fn merge_into(self, into: usize) -> Option<InBounds<P, T::Merged>> {
        T::merge_axes(self.target, self.axis, into)
    }
}

impl<P: Translate, T: SplitAt> AxisSelection<InBounds<P, T>> {
    pub fn split_at(self, index: usize) -> Option<InBoundsPair<P, T::Part, T::Part>> {
        T::split_at(self.target, self.axis, index)
    }
}

impl<P: Translate, T: SplitAxis> AxisSelection<InBounds<P, T>> {
    pub fn split(self) -> Option<InBoundsPair<P, T::Origins, T::Body>> {
        T::split_axis(self.target, self.axis)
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
