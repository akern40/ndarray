#![no_std]

extern crate alloc;

use alloc::rc::Rc;
use alloc::sync::Arc;
use core::fmt;
use core::mem;
use core::ops::{Deref, DerefMut};

use nd_core::{Array, ArrayRef, OffsetIter, RawArrayParts, validate_cursor_storage_layout};
use nd_layout::{IndexSpace, Layout, Ranked};
use nd_storage::{CursorMut, CursorStorageMut, StableStorage};

pub struct ArcArray<O: StableStorage, L: Layout> {
    parts: RawArrayParts<O::Cursor, L>,
    owner: Arc<O>,
    zero_position: usize,
}

unsafe impl<O: StableStorage, L: Layout> Send for ArcArray<O, L>
where
    O: Send + Sync,
    L: Send,
{
}

unsafe impl<O: StableStorage, L: Layout> Sync for ArcArray<O, L>
where
    O: Send + Sync,
    L: Sync,
{
}

impl<O: StableStorage, L: Layout> ArcArray<O, L> {
    #[must_use]
    pub fn try_new(owner: O, layout: L, zero_position: usize) -> Option<Self> {
        Self::try_from_arc(Arc::new(owner), layout, zero_position)
    }

    #[must_use]
    pub fn try_from_arc(owner: Arc<O>, layout: L, zero_position: usize) -> Option<Self> {
        if !layout.is_unique() {
            return None;
        }
        validate_cursor_storage_layout(&*owner, &layout, zero_position)?;
        let cursor = unsafe { owner.cursor_at(zero_position) };
        let parts = unsafe { RawArrayParts::new(cursor, layout) };
        Some(Self {
            parts,
            owner,
            zero_position,
        })
    }

    #[inline]
    #[must_use]
    pub const fn owner(&self) -> &Arc<O> {
        &self.owner
    }

    #[inline]
    #[must_use]
    pub const fn zero_position(&self) -> usize {
        self.zero_position
    }

    #[inline]
    #[must_use]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.owner)
    }

    #[inline]
    #[must_use]
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.owner) == 1 && Arc::weak_count(&self.owner) == 0
    }

    pub fn try_into_owned(self) -> Result<Array<O, L>, Self> {
        let Self {
            parts,
            owner,
            zero_position,
        } = self;
        match Arc::try_unwrap(owner) {
            Ok(unique) => {
                let (_, layout) = parts.into_parts();
                let Some(array) = Array::try_new(unique, layout, zero_position) else {
                    unreachable!();
                };
                Ok(array)
            }
            Err(owner) => Err(Self {
                parts,
                owner,
                zero_position,
            }),
        }
    }
}

impl<O: StableStorage + Clone, L: Layout> ArcArray<O, L> {
    pub fn ensure_unique(&mut self) {
        if self.is_unique() {
            return;
        }
        let cloned = Arc::new((*self.owner).clone());
        let cursor = unsafe { cloned.cursor_at(self.zero_position) };
        let old = mem::replace(&mut self.owner, cloned);
        unsafe { self.parts.set_cursor(cursor) };
        drop(old);
    }
}

impl<O: StableStorage, L: Layout + Clone> Clone for ArcArray<O, L> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            parts: self.parts.clone(),
            owner: Arc::clone(&self.owner),
            zero_position: self.zero_position,
        }
    }
}

impl<O: StableStorage, L: Layout> Deref for ArcArray<O, L> {
    type Target = ArrayRef<O::Cursor, L>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.parts.as_array_ref()
    }
}

impl<O: StableStorage + CursorStorageMut + Clone, L: Layout> DerefMut for ArcArray<O, L>
where
    O::Cursor: CursorMut,
{
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.ensure_unique();
        unsafe { self.parts.as_array_ref_mut() }
    }
}

impl<'a, O: StableStorage, L: Layout> IntoIterator for &'a ArcArray<O, L> {
    type Item = <O::Cursor as nd_storage::Cursor>::Item<'a>;
    type IntoIter = OffsetIter<'a, O::Cursor, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<O: StableStorage, L: Layout> Ranked for ArcArray<O, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.parts.layout().ndim()
    }
}

impl<O: StableStorage, L: Layout> IndexSpace for ArcArray<O, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.parts.layout().shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.parts.layout().contains(index)
    }
}

impl<O: StableStorage + fmt::Debug, L: Layout + fmt::Debug> fmt::Debug for ArcArray<O, L>
where
    O::Cursor: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArcArray")
            .field("parts", &self.parts)
            .field("owner", &self.owner)
            .field("zero_position", &self.zero_position)
            .finish()
    }
}

pub struct RcArray<O: StableStorage, L: Layout> {
    parts: RawArrayParts<O::Cursor, L>,
    owner: Rc<O>,
    zero_position: usize,
}

impl<O: StableStorage, L: Layout> RcArray<O, L> {
    #[must_use]
    pub fn try_new(owner: O, layout: L, zero_position: usize) -> Option<Self> {
        Self::try_from_rc(Rc::new(owner), layout, zero_position)
    }

    #[must_use]
    pub fn try_from_rc(owner: Rc<O>, layout: L, zero_position: usize) -> Option<Self> {
        if !layout.is_unique() {
            return None;
        }
        validate_cursor_storage_layout(&*owner, &layout, zero_position)?;
        let cursor = unsafe { owner.cursor_at(zero_position) };
        let parts = unsafe { RawArrayParts::new(cursor, layout) };
        Some(Self {
            parts,
            owner,
            zero_position,
        })
    }

    #[inline]
    #[must_use]
    pub const fn owner(&self) -> &Rc<O> {
        &self.owner
    }

    #[inline]
    #[must_use]
    pub const fn zero_position(&self) -> usize {
        self.zero_position
    }

    #[inline]
    #[must_use]
    pub fn strong_count(&self) -> usize {
        Rc::strong_count(&self.owner)
    }

    #[inline]
    #[must_use]
    pub fn is_unique(&self) -> bool {
        Rc::strong_count(&self.owner) == 1 && Rc::weak_count(&self.owner) == 0
    }

    pub fn try_into_owned(self) -> Result<Array<O, L>, Self> {
        let Self {
            parts,
            owner,
            zero_position,
        } = self;
        match Rc::try_unwrap(owner) {
            Ok(unique) => {
                let (_, layout) = parts.into_parts();
                let Some(array) = Array::try_new(unique, layout, zero_position) else {
                    unreachable!();
                };
                Ok(array)
            }
            Err(owner) => Err(Self {
                parts,
                owner,
                zero_position,
            }),
        }
    }
}

impl<O: StableStorage + Clone, L: Layout> RcArray<O, L> {
    pub fn ensure_unique(&mut self) {
        if self.is_unique() {
            return;
        }
        let cloned = Rc::new((*self.owner).clone());
        let cursor = unsafe { cloned.cursor_at(self.zero_position) };
        let old = mem::replace(&mut self.owner, cloned);
        unsafe { self.parts.set_cursor(cursor) };
        drop(old);
    }
}

impl<O: StableStorage, L: Layout + Clone> Clone for RcArray<O, L> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            parts: self.parts.clone(),
            owner: Rc::clone(&self.owner),
            zero_position: self.zero_position,
        }
    }
}

impl<O: StableStorage, L: Layout> Deref for RcArray<O, L> {
    type Target = ArrayRef<O::Cursor, L>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.parts.as_array_ref()
    }
}

impl<O: StableStorage + CursorStorageMut + Clone, L: Layout> DerefMut for RcArray<O, L>
where
    O::Cursor: CursorMut,
{
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.ensure_unique();
        unsafe { self.parts.as_array_ref_mut() }
    }
}

impl<'a, O: StableStorage, L: Layout> IntoIterator for &'a RcArray<O, L> {
    type Item = <O::Cursor as nd_storage::Cursor>::Item<'a>;
    type IntoIter = OffsetIter<'a, O::Cursor, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<O: StableStorage, L: Layout> Ranked for RcArray<O, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.parts.layout().ndim()
    }
}

impl<O: StableStorage, L: Layout> IndexSpace for RcArray<O, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.parts.layout().shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.parts.layout().contains(index)
    }
}

impl<O: StableStorage + fmt::Debug, L: Layout + fmt::Debug> fmt::Debug for RcArray<O, L>
where
    O::Cursor: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RcArray")
            .field("parts", &self.parts)
            .field("owner", &self.owner)
            .field("zero_position", &self.zero_position)
            .finish()
    }
}
