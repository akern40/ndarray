use core::marker::PhantomData;

use nd_layout::{
    AxisChunkPlan, Bounded, Extent, InBounds, Layout, SplitAt, SplitLayouts, StepAxis, TilePlan,
    Translate,
};
use nd_storage::{Cursor, CursorMut};

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub(crate) struct Placed<C>(C);

impl<C: Copy> Placed<C> {
    #[inline]
    pub(crate) const fn new(cursor: C) -> Self {
        Self(cursor)
    }

    #[inline]
    pub(crate) const fn cursor(self) -> C {
        self.0
    }
}

impl<C: Cursor> Translate for Placed<C> {
    #[inline]
    unsafe fn translated(self, offset: isize) -> Self {
        let mut cursor = self.0;
        unsafe { cursor.advance(offset) };
        Self(cursor)
    }
}

pub(crate) type CursorBounds<C, T> = InBounds<Placed<C>, T>;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Shared<'a, C: Cursor, T> {
    placed: CursorBounds<C, T>,
    _marker: PhantomData<&'a ()>,
}

impl<'a, C: Cursor, T> Shared<'a, C, T> {
    #[inline]
    pub(crate) const unsafe fn new(placed: CursorBounds<C, T>) -> Self {
        Self {
            placed,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) const fn inner(&self) -> &T {
        self.placed.inner()
    }

    #[inline]
    pub(crate) fn into_placed(self) -> CursorBounds<C, T> {
        self.placed
    }

    #[inline]
    pub(crate) fn narrow<U, F>(self, transform: F) -> Option<Shared<'a, C, U>>
    where
        F: FnOnce(CursorBounds<C, T>) -> Option<CursorBounds<C, U>>,
    {
        let placed = transform(self.placed)?;
        Some(unsafe { Shared::new(placed) })
    }
}

impl<'a, C: Cursor, T> Shared<'a, C, T> {
    #[inline]
    pub(crate) fn derive<'p, U, F>(&'p self, derive: F) -> Option<Shared<'a, C, U>>
    where
        F: FnOnce(&'p CursorBounds<C, T>) -> Option<CursorBounds<C, U>>,
    {
        let placed = derive(&self.placed)?;
        Some(unsafe { Shared::new(placed) })
    }

    #[inline]
    pub(crate) fn split<U, F>(self, split: F) -> Option<(Shared<'a, C, U>, Shared<'a, C, U>)>
    where
        F: FnOnce(CursorBounds<C, T>) -> Option<(CursorBounds<C, U>, CursorBounds<C, U>)>,
    {
        let (left, right) = split(self.placed)?;
        let left = unsafe { Shared::new(left) };
        let right = unsafe { Shared::new(right) };
        Some((left, right))
    }
}

impl<'a, C: Cursor, O: Bounded, I: Layout + Clone> Shared<'a, C, TilePlan<O, I>> {
    #[inline]
    pub(crate) fn tile_at(&self, offset: isize) -> Option<Shared<'a, C, I>> {
        let placed = self.placed.tile_at(offset)?;
        Some(unsafe { Shared::new(placed) })
    }
}

impl<'a, C: Cursor, L: Layout + Clone> Shared<'a, C, AxisChunkPlan<L>> {
    #[inline]
    pub(crate) fn chunk_at(&self, index: usize) -> Option<Shared<'a, C, L>> {
        let placed = self.placed.chunk_at(index)?;
        Some(unsafe { Shared::new(placed) })
    }
}

unsafe impl<C: Cursor, T: Send> Send for Shared<'_, C, T> where C::Elem: Sync {}

unsafe impl<C: Cursor, T: Sync> Sync for Shared<'_, C, T> where C::Elem: Sync {}

#[derive(Debug)]
pub(crate) struct Exclusive<'a, C: CursorMut, T> {
    placed: CursorBounds<C, T>,
    _marker: PhantomData<&'a mut C>,
}

unsafe impl<C: CursorMut, T: Send> Send for Exclusive<'_, C, T> where C::Elem: Send {}

unsafe impl<C: CursorMut, T: Sync> Sync for Exclusive<'_, C, T> where C::Elem: Sync {}

impl<'a, C: CursorMut, T> Exclusive<'a, C, T> {
    #[inline]
    pub(crate) const unsafe fn new(placed: CursorBounds<C, T>) -> Self {
        Self {
            placed,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) const fn inner(&self) -> &T {
        self.placed.inner()
    }

    #[inline]
    pub(crate) fn into_placed(self) -> CursorBounds<C, T> {
        self.placed
    }

    #[inline]
    const fn rewrap(placed: CursorBounds<C, T>) -> Self {
        unsafe { Self::new(placed) }
    }

    #[inline]
    pub(crate) fn narrow<U, F>(self, transform: F) -> Option<Exclusive<'a, C, U>>
    where
        F: FnOnce(CursorBounds<C, T>) -> Option<CursorBounds<C, U>>,
    {
        let placed = transform(self.placed)?;
        Some(Exclusive::rewrap(placed))
    }

    #[inline]
    pub(crate) fn reborrow<'p, U, F>(&'p mut self, derive: F) -> Option<Exclusive<'p, C, U>>
    where
        F: FnOnce(&'p CursorBounds<C, T>) -> Option<CursorBounds<C, U>>,
    {
        let placed = derive(&self.placed)?;
        Some(Exclusive::rewrap(placed))
    }

    #[inline]
    pub(crate) unsafe fn part_unchecked<U, F>(&self, part: F) -> Option<Exclusive<'a, C, U>>
    where
        F: FnOnce(&CursorBounds<C, T>) -> Option<CursorBounds<C, U>>,
    {
        let placed = part(&self.placed)?;
        Some(unsafe { Exclusive::new(placed) })
    }

    #[inline]
    pub(crate) unsafe fn split_unchecked<U, F>(
        self,
        split: F,
    ) -> Option<(Exclusive<'a, C, U>, Exclusive<'a, C, U>)>
    where
        F: FnOnce(CursorBounds<C, T>) -> Option<(CursorBounds<C, U>, CursorBounds<C, U>)>,
    {
        let (left, right) = split(self.placed)?;
        let left = unsafe { Exclusive::new(left) };
        let right = unsafe { Exclusive::new(right) };
        Some((left, right))
    }
}

impl<'a, C: Cursor, O: Bounded, I> Shared<'a, C, TilePlan<O, I>> {
    #[inline]
    pub(crate) fn into_spanned(self) -> (Shared<'a, C, TilePlan<Option<Extent>, I>>, O) {
        let (placed, outer) = self.placed.into_spanned();
        (unsafe { Shared::new(placed) }, outer)
    }
}

impl<'a, C: CursorMut, O: Bounded, I> Exclusive<'a, C, TilePlan<O, I>> {
    #[inline]
    pub(crate) fn into_spanned(self) -> (Exclusive<'a, C, TilePlan<Option<Extent>, I>>, O) {
        let (placed, outer) = self.placed.into_spanned();
        (Exclusive::rewrap(placed), outer)
    }
}

impl<'a, C: CursorMut, I> Exclusive<'a, C, TilePlan<Option<Extent>, I>> {
    #[inline]
    pub(crate) unsafe fn with_outer<O: Bounded>(
        self,
        outer: O,
    ) -> Option<Exclusive<'a, C, TilePlan<O, I>>>
    where
        I: Bounded,
    {
        let placed = self
            .placed
            .try_map(|plan| Some((TilePlan::new(outer, plan.into_parts().1), 0)))?;
        Some(unsafe { Exclusive::new(placed) })
    }
}

pub(crate) fn step_outer<C, O, I>(
    plan: CursorBounds<C, TilePlan<O, I>>,
    steps: &[isize],
) -> Option<CursorBounds<C, TilePlan<O, I>>>
where
    C: Cursor,
    O: StepAxis<Stepped = O>,
    I: Bounded,
{
    if steps.len() != plan.inner().outer().ndim() {
        return None;
    }
    steps
        .iter()
        .enumerate()
        .try_fold(plan, |plan, (axis, &step)| {
            plan.try_map_outer(|outer| outer.step_axis(axis, step))
        })
}

impl<'a, C: CursorMut, O: Bounded, I: Layout + Clone> Exclusive<'a, C, TilePlan<O, I>> {
    #[inline]
    pub(crate) unsafe fn tile_unchecked(&self, offset: isize) -> Option<Exclusive<'a, C, I>> {
        unsafe { self.part_unchecked(|plan| plan.tile_at(offset)) }
    }
}

impl<'a, C: CursorMut, L: Layout + Clone> Exclusive<'a, C, AxisChunkPlan<L>> {
    #[inline]
    pub(crate) unsafe fn chunk_unchecked(&self, index: usize) -> Option<Exclusive<'a, C, L>> {
        unsafe { self.part_unchecked(|plan| plan.chunk_at(index)) }
    }
}

pub(crate) type TilePair<C, O, I> = (
    CursorBounds<C, TilePlan<O, I>>,
    CursorBounds<C, TilePlan<O, I>>,
);

pub(crate) fn split_outer<C, O, I>(
    plan: CursorBounds<C, TilePlan<O, I>>,
    axis: usize,
    index: usize,
) -> Option<TilePair<C, O::Part, I>>
where
    C: Cursor,
    O: SplitAt,
    I: Bounded + Clone,
{
    plan.try_split(|plan| {
        let (outer, inner) = plan.into_parts();
        let (left, right) = InBounds::unplaced(outer).split_at(axis, index)?;
        let (translation, right) = right.into_parts();
        Some(SplitLayouts::new(
            TilePlan::new(left.into_inner(), inner.clone()),
            TilePlan::new(right, inner),
            translation,
        ))
    })
}
