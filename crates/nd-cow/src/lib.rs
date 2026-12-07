#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};

use nd_core::{Array, ArrayRef, ArrayView, OffsetIter, RawArrayParts};
use nd_layout::{IndexSpace, Layout, Order, Ranked};
use nd_owned::OwnedBuf;
use nd_storage::{Cursor, CursorMut, CursorStorageMut, PtrCursor, StableStorage};
use nd_strided::{StridedLayoutDyn, StridedLayoutN};

pub trait ToOwnedArray<L: Layout>: StableStorage + Sized {
    fn to_owned_array(array: &ArrayRef<Self::Cursor, L>) -> Array<Self, L>;
}

impl<T: Clone, const N: usize> ToOwnedArray<StridedLayoutN<N>> for OwnedBuf<T> {
    fn to_owned_array(
        array: &ArrayRef<PtrCursor<T>, StridedLayoutN<N>>,
    ) -> Array<Self, StridedLayoutN<N>> {
        let data: Vec<T> = array.collect();
        let buf = Self::from(data);
        let Some(layout) = StridedLayoutN::contiguous(*array.layout().shape(), Order::RowMajor)
        else {
            unreachable!();
        };
        let Some(owned) = Array::try_new(buf, layout, 0) else {
            unreachable!();
        };
        owned
    }
}

impl<T: Clone> ToOwnedArray<StridedLayoutDyn> for OwnedBuf<T> {
    fn to_owned_array(
        array: &ArrayRef<PtrCursor<T>, StridedLayoutDyn>,
    ) -> Array<Self, StridedLayoutDyn> {
        let data: Vec<T> = array.collect();
        let buf = Self::from(data);
        let Some(layout) =
            StridedLayoutDyn::contiguous(array.layout().shape().clone(), Order::RowMajor)
        else {
            unreachable!();
        };
        let Some(owned) = Array::try_new(buf, layout, 0) else {
            unreachable!();
        };
        owned
    }
}

enum CowOwner<'a, O> {
    Borrowed(PhantomData<&'a ()>),
    Owned(O),
}

impl<O: fmt::Debug> fmt::Debug for CowOwner<'_, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Borrowed(_) => f.write_str("Borrowed"),
            Self::Owned(owner) => f.debug_tuple("Owned").field(owner).finish(),
        }
    }
}

pub struct CowArray<'a, O: StableStorage, L: Layout> {
    parts: RawArrayParts<O::Cursor, L>,
    owner: CowOwner<'a, O>,
}

unsafe impl<O: StableStorage, L: Layout> Send for CowArray<'_, O, L>
where
    O: Send,
    <O::Cursor as Cursor>::Elem: Sync,
    L: Send,
{
}

unsafe impl<O: StableStorage, L: Layout> Sync for CowArray<'_, O, L>
where
    O: Sync,
    <O::Cursor as Cursor>::Elem: Sync,
    L: Sync,
{
}

impl<'a, O: StableStorage, L: Layout> CowArray<'a, O, L> {
    #[inline]
    #[must_use]
    pub fn from_view(view: ArrayView<'a, O::Cursor, L>) -> Self {
        let (cursor, layout) = view.into_parts();
        let parts = unsafe { RawArrayParts::new(cursor, layout) };
        Self {
            parts,
            owner: CowOwner::Borrowed(PhantomData),
        }
    }

    #[inline]
    #[must_use]
    pub fn from_owned(array: Array<O, L>) -> Self {
        let cursor = array.cursor();
        let (owner, layout) = array.into_parts();
        let parts = unsafe { RawArrayParts::new(cursor, layout) };
        Self {
            parts,
            owner: CowOwner::Owned(owner),
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_borrowed(&self) -> bool {
        matches!(self.owner, CowOwner::Borrowed(_))
    }

    #[inline]
    #[must_use]
    pub const fn is_owned(&self) -> bool {
        matches!(self.owner, CowOwner::Owned(_))
    }
}

impl<O: ToOwnedArray<L>, L: Layout> CowArray<'_, O, L> {
    pub fn ensure_owned(&mut self) {
        if self.is_owned() {
            return;
        }
        let array = O::to_owned_array(self.parts.as_array_ref());
        let cursor = array.cursor();
        let (owner, layout) = array.into_parts();
        self.owner = CowOwner::Owned(owner);
        unsafe { self.parts.set_parts(cursor, layout) };
    }

    #[must_use]
    pub fn into_owned(self) -> Array<O, L> {
        match self.owner {
            CowOwner::Owned(owner) => unsafe { Array::from_raw_parts(self.parts, owner) },
            CowOwner::Borrowed(_) => O::to_owned_array(self.parts.as_array_ref()),
        }
    }
}

impl<'a, O: StableStorage, L: Layout> From<ArrayView<'a, O::Cursor, L>> for CowArray<'a, O, L> {
    #[inline]
    fn from(view: ArrayView<'a, O::Cursor, L>) -> Self {
        Self::from_view(view)
    }
}

impl<O: StableStorage, L: Layout> From<Array<O, L>> for CowArray<'_, O, L> {
    #[inline]
    fn from(array: Array<O, L>) -> Self {
        Self::from_owned(array)
    }
}

impl<O: ToOwnedArray<L>, L: Layout + Clone> Clone for CowArray<'_, O, L> {
    fn clone(&self) -> Self {
        match &self.owner {
            CowOwner::Borrowed(_) => Self {
                parts: self.parts.clone(),
                owner: CowOwner::Borrowed(PhantomData),
            },
            CowOwner::Owned(_) => Self::from_owned(O::to_owned_array(self.parts.as_array_ref())),
        }
    }
}

impl<O: StableStorage, L: Layout> Deref for CowArray<'_, O, L> {
    type Target = ArrayRef<O::Cursor, L>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.parts.as_array_ref()
    }
}

impl<O: ToOwnedArray<L> + CursorStorageMut, L: Layout> DerefMut for CowArray<'_, O, L>
where
    O::Cursor: CursorMut,
{
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.ensure_owned();
        unsafe { self.parts.as_array_ref_mut() }
    }
}

impl<'a, O: StableStorage, L: Layout> IntoIterator for &'a CowArray<'_, O, L> {
    type Item = <O::Cursor as Cursor>::Item<'a>;
    type IntoIter = OffsetIter<'a, O::Cursor, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<O: StableStorage, L: Layout> Ranked for CowArray<'_, O, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.parts.layout().ndim()
    }
}

impl<O: StableStorage, L: Layout> IndexSpace for CowArray<'_, O, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.parts.layout().shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.parts.layout().contains(index)
    }
}

impl<O: StableStorage + fmt::Debug, L: Layout + fmt::Debug> fmt::Debug for CowArray<'_, O, L>
where
    O::Cursor: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CowArray")
            .field("parts", &self.parts)
            .field("owner", &self.owner)
            .finish()
    }
}
