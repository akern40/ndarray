use crate::{
    AxisChunkPlan, AxisChunks, AxisRange, AxisWindows, Bounded, ExactChunks, Extent, InBoundsPair,
    IndexAxis, InsertAxis, InvertAxis, LaneLayout, Lanes, Layout, MergeAxes, Ranked, ReorderAxes,
    Reshape, ShapeN, SliceAxis, SplitAt, SplitLayouts, StepAxis, TilePlan, Windows,
};
#[cfg(feature = "alloc")]
use crate::{ReshapeDyn, ShapeDyn};

pub trait Translate: Copy {
    #[must_use]
    unsafe fn translated(self, offset: isize) -> Self;
}

impl Translate for isize {
    #[inline]
    unsafe fn translated(self, offset: isize) -> Self {
        self.wrapping_add(offset)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct InBounds<P, T> {
    origin: P,
    inner: T,
}

pub type InBoundsTiles<P, OuterL, InnerL> = InBounds<P, TilePlan<OuterL, InnerL>>;

impl<P, T> InBounds<P, T> {
    #[inline]
    pub const unsafe fn new_unchecked(origin: P, inner: T) -> Self {
        Self { origin, inner }
    }

    #[inline]
    pub const fn inner(&self) -> &T {
        &self.inner
    }

    #[inline]
    pub const unsafe fn set_origin(&mut self, origin: P)
    where
        P: Copy,
    {
        self.origin = origin;
    }

    #[inline]
    pub fn into_inner(self) -> T {
        self.inner
    }

    #[inline]
    pub fn into_parts(self) -> (P, T) {
        (self.origin, self.inner)
    }
}

impl<T> InBounds<isize, T> {
    #[inline]
    pub const fn unplaced(inner: T) -> Self {
        Self { origin: 0, inner }
    }
}

impl<P: Copy, T> InBounds<P, T> {
    #[inline]
    pub const fn origin(&self) -> P {
        self.origin
    }

    #[inline]
    pub const fn as_ref(&self) -> InBounds<P, &T> {
        InBounds {
            origin: self.origin,
            inner: &self.inner,
        }
    }
}

impl<P, T: Clone> InBounds<P, &T> {
    #[inline]
    pub fn cloned(self) -> InBounds<P, T> {
        InBounds {
            origin: self.origin,
            inner: self.inner.clone(),
        }
    }
}

impl<P: Translate, O: Bounded, I> InBounds<P, TilePlan<O, I>> {
    #[inline]
    pub fn into_spanned(self) -> (InBounds<P, TilePlan<Option<Extent>, I>>, O) {
        let (outer, inner) = self.inner.into_parts();
        let spanned = InBounds {
            origin: self.origin,
            inner: TilePlan::new(outer.bounds(), inner),
        };
        (spanned, outer)
    }
}

impl<P: Translate, T: Bounded> InBounds<P, T> {
    #[inline]
    pub fn try_map<U, F>(self, transform: F) -> Option<InBounds<P, U>>
    where
        U: Bounded,
        F: FnOnce(T) -> Option<(U, isize)>,
    {
        let parent = self.inner.bounds();
        let (inner, translation) = transform(self.inner)?;
        place_within(self.origin, parent, inner, translation)
    }

    #[inline]
    pub fn try_derive<U, F>(&self, derive: F) -> Option<InBounds<P, U>>
    where
        U: Bounded,
        F: FnOnce(&T) -> Option<(U, isize)>,
    {
        let (inner, translation) = derive(&self.inner)?;
        place_within(self.origin, self.inner.bounds(), inner, translation)
    }

    #[inline]
    pub fn try_split<U, F>(self, split: F) -> Option<(InBounds<P, U>, InBounds<P, U>)>
    where
        U: Bounded,
        F: FnOnce(T) -> Option<SplitLayouts<U>>,
    {
        let parent = self.inner.bounds();
        let (left, right, translation) = split(self.inner)?.into_parts();
        Some((
            place_within(self.origin, parent, left, 0)?,
            place_within(self.origin, parent, right, translation)?,
        ))
    }
}

impl<P, T: Ranked> Ranked for InBounds<P, T> {
    type NDim = T::NDim;

    #[inline]
    fn ndim(&self) -> usize {
        self.inner.ndim()
    }
}

impl<P, O, I> InBounds<P, TilePlan<O, I>>
where
    P: Translate,
    O: Bounded,
    I: Layout + Clone,
{
    #[inline]
    pub fn tile_at(&self, offset: isize) -> Option<InBounds<P, I>> {
        if !self.inner.outer().bounds()?.contains_offset(offset) {
            return None;
        }
        Some(self.translated_child(self.inner.inner(), offset))
    }
}

impl<P: Translate, O: Bounded, I: Bounded> InBounds<P, TilePlan<O, I>> {
    #[inline]
    pub fn try_map_outer<U, F>(self, transform: F) -> Option<InBoundsTiles<P, U, I>>
    where
        U: Bounded,
        F: FnOnce(InBounds<isize, O>) -> Option<InBounds<isize, U>>,
    {
        self.try_map(|plan| {
            let (outer, inner) = plan.into_parts();
            let (translation, outer) = transform(InBounds::unplaced(outer))?.into_parts();
            Some((TilePlan::new(outer, inner), translation))
        })
    }
}

impl<P: Translate, L: Layout + Clone> InBounds<P, AxisChunkPlan<L>> {
    #[inline]
    pub fn chunk_at(&self, index: usize) -> Option<InBounds<P, L>> {
        let (chunk, offset) = self.inner.chunk_at(index)?;
        Some(self.translated_child(chunk, offset))
    }
}

impl<P: Translate, T> InBounds<P, T> {
    #[inline]
    fn translated_child<L: Layout + Clone>(&self, child: &L, offset: isize) -> InBounds<P, L> {
        let origin = if child.extent().is_some() {
            unsafe { self.origin.translated(offset) }
        } else {
            self.origin
        };
        InBounds {
            origin,
            inner: child.clone(),
        }
    }
}

impl<P: Translate, L: Layout> InBounds<P, L> {
    #[inline]
    pub fn position(&self, index: &L::Index) -> Option<P> {
        let offset = self.inner.offset(index)?;
        Some(unsafe { self.origin.translated(offset) })
    }
}

#[inline]
fn place_within<P: Translate, U: Bounded>(
    origin: P,
    parent: Option<Extent>,
    inner: U,
    translation: isize,
) -> Option<InBounds<P, U>> {
    let origin = match inner.bounds() {
        Some(child) => translated_within(origin, parent?, child, translation)?,
        None => origin,
    };
    Some(InBounds { origin, inner })
}

#[inline]
fn translated_within<P: Translate>(
    origin: P,
    parent: Extent,
    child: Extent,
    translation: isize,
) -> Option<P> {
    if !parent.contains(&child.shifted(translation)?) {
        return None;
    }
    if translation == 0 {
        return Some(origin);
    }
    parent
        .contains_offset(translation)
        .then(|| unsafe { origin.translated(translation) })
}

impl<P: Translate, L: Layout> InBounds<P, L> {
    #[inline]
    pub fn reverse_axes(self) -> Option<InBounds<P, L::Reordered>>
    where
        L: ReorderAxes,
    {
        L::reverse_axes(self)
    }

    #[inline]
    pub fn swap_axes(self, first: usize, second: usize) -> Option<InBounds<P, L::Reordered>>
    where
        L: ReorderAxes,
    {
        L::swap_axes(self, first, second)
    }

    #[inline]
    pub fn permute_axes(self, order: &[usize]) -> Option<InBounds<P, L::Reordered>>
    where
        L: ReorderAxes,
    {
        L::permute_axes(self, order)
    }

    #[inline]
    pub fn invert_axis(self, axis: usize) -> Option<InBounds<P, L::Inverted>>
    where
        L: InvertAxis,
    {
        L::invert_axis(self, axis)
    }

    #[inline]
    pub fn slice_axis(self, axis: usize, range: AxisRange) -> Option<InBounds<P, L::Sliced>>
    where
        L: SliceAxis,
    {
        L::slice_axis(self, axis, range)
    }

    #[inline]
    pub fn step_axis(self, axis: usize, step: isize) -> Option<InBounds<P, L::Stepped>>
    where
        L: StepAxis,
    {
        L::step_axis(self, axis, step)
    }

    #[inline]
    pub fn index_axis(self, axis: usize, index: usize) -> Option<InBounds<P, L::Indexed>>
    where
        L: IndexAxis,
    {
        L::index_axis(self, axis, index)
    }

    #[inline]
    pub fn insert_axis(self, axis: usize) -> Option<InBounds<P, L::Inserted>>
    where
        L: InsertAxis,
    {
        L::insert_axis(self, axis)
    }

    #[inline]
    pub fn merge_axes(self, take: usize, into: usize) -> Option<InBounds<P, L::Merged>>
    where
        L: MergeAxes,
    {
        L::merge_axes(self, take, into)
    }

    #[inline]
    pub fn split_at(self, axis: usize, index: usize) -> Option<InBoundsPair<P, L::Part, L::Part>>
    where
        L: SplitAt,
    {
        L::split_at(self, axis, index)
    }

    #[inline]
    pub fn lanes_plan(&self, axis: usize) -> Option<InBoundsTiles<P, L::Outer, L::Lane>>
    where
        L: Lanes,
    {
        L::lanes_plan(self, axis)
    }

    #[inline]
    pub fn exact_chunks_plan(
        &self,
        chunk_shape: &L::Shape,
    ) -> Option<InBoundsTiles<P, L::Outer, L::Chunk>>
    where
        L: ExactChunks,
    {
        L::exact_chunks_plan(self, chunk_shape)
    }

    #[inline]
    pub fn windows_plan(
        &self,
        window_shape: &L::Shape,
    ) -> Option<InBoundsTiles<P, L::Outer, L::Window>>
    where
        L: Windows,
    {
        L::windows_plan(self, window_shape)
    }

    #[inline]
    pub fn axis_chunks_plan(
        &self,
        axis: usize,
        chunk_size: usize,
    ) -> Option<InBounds<P, AxisChunkPlan<L>>>
    where
        L: AxisChunks,
    {
        L::axis_chunks_plan(self, axis, chunk_size)
    }

    #[inline]
    pub fn axis_windows_plan(
        &self,
        axis: usize,
        window_size: usize,
    ) -> Option<InBoundsTiles<P, L::Outer, L::Window>>
    where
        L: AxisWindows,
    {
        L::axis_windows_plan(self, axis, window_size)
    }

    #[inline]
    pub fn axis_plan(&self, axis: usize) -> Option<InBoundsTiles<P, LaneLayout, L::Indexed>>
    where
        L: IndexAxis,
    {
        L::axis_plan(self, axis)
    }

    #[inline]
    pub fn reshape<const M: usize>(self, target: ShapeN<M>) -> Option<InBounds<P, L::Reshaped<M>>>
    where
        L: Reshape,
    {
        L::reshape(self, target)
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub fn reshape_dyn(self, target: ShapeDyn) -> Option<InBounds<P, <L as ReshapeDyn>::Reshaped>>
    where
        L: ReshapeDyn,
    {
        L::reshape_dyn(self, target)
    }
}
