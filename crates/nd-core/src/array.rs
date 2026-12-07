use core::borrow::Borrow;
use core::mem::size_of;

use nd_layout::{AffineTraversal, IndexSpace, Layout, Ranked, Shape};
use nd_storage::{Cursor, CursorStorage, MutAccess, Storage};

use crate::traversal::{
    collect_mapped_array, fold_fallback, fold_validated, for_each_validated, validate_plan,
};
use crate::{FromArray, Map, OffsetIter};

#[derive(Debug, Clone, Copy)]
pub struct ArrayBase<S: Storage, L: Layout> {
    storage: S,
    layout: L,
    zero_position: usize,
}

impl<S: Storage, L: Layout> ArrayBase<S, L> {
    #[must_use]
    pub fn try_compose(storage: S, layout: L, zero_position: usize) -> Option<Self> {
        validate_storage_layout(&storage, &layout, zero_position)?;
        Some(Self {
            storage,
            layout,
            zero_position,
        })
    }

    #[must_use]
    pub const fn storage(&self) -> &S {
        &self.storage
    }

    #[must_use]
    pub const fn storage_mut(&mut self) -> &mut S {
        &mut self.storage
    }

    #[must_use]
    pub const fn layout(&self) -> &L {
        &self.layout
    }

    #[must_use]
    pub const fn zero_position(&self) -> usize {
        self.zero_position
    }

    #[must_use]
    pub fn into_parts(self) -> (S, L, usize) {
        (self.storage, self.layout, self.zero_position)
    }
}

impl<S: CursorStorage, L: Layout> ArrayBase<S, L> {
    #[must_use]
    pub fn get<'a>(&'a self, index: &L::Index) -> Option<<S::Cursor as Cursor>::Item<'a>>
    where
        S::Cursor: 'a,
    {
        let offset = self.layout.offset(index)?;
        let position = self.storage.displace(self.zero_position, offset)?;
        if position >= self.storage.cursor_len() {
            return None;
        }
        let cursor = unsafe { self.storage.cursor_at(position) };
        Some(unsafe { cursor.read() })
    }

    #[must_use]
    pub fn iter(&self) -> OffsetIter<'_, S, L> {
        OffsetIter::new(self)
    }
}

impl<S: CursorStorage, L: AffineTraversal> ArrayBase<S, L> {
    pub fn for_each<'a, F>(&'a self, mut f: F)
    where
        S::Cursor: 'a,
        F: FnMut(<S::Cursor as Cursor>::Item<'a>),
    {
        if let Some(plan) = self.layout.unordered_plan()
            && let Some(validated) =
                validate_plan(self.storage.cursor_len(), self.zero_position, &plan)
        {
            for_each_validated(&self.storage, validated, f);
            return;
        }
        fold_fallback(self, (), |(), item| f(item));
    }

    #[must_use]
    pub fn reduce<'a, B, F>(&'a self, init: B, f: F) -> B
    where
        S::Cursor: 'a,
        F: FnMut(B, <S::Cursor as Cursor>::Item<'a>) -> B,
    {
        if let Some(plan) = self.layout.unordered_plan()
            && let Some(validated) =
                validate_plan(self.storage.cursor_len(), self.zero_position, &plan)
        {
            return fold_validated(&self.storage, validated, init, f);
        }
        fold_fallback(self, init, f)
    }

    #[must_use]
    pub fn fold<'a, B, F>(&'a self, init: B, f: F) -> B
    where
        S::Cursor: 'a,
        F: FnMut(B, <S::Cursor as Cursor>::Item<'a>) -> B,
    {
        if let Some(plan) = self.layout.ordered_plan()
            && let Some(validated) =
                validate_plan(self.storage.cursor_len(), self.zero_position, &plan)
        {
            return fold_validated(&self.storage, validated, init, f);
        }
        fold_fallback(self, init, f)
    }

    #[must_use]
    pub const fn map<'a, U, F>(&'a self, f: F) -> Map<'a, S, L, F>
    where
        S::Cursor: 'a,
        F: FnMut(<S::Cursor as Cursor>::Item<'a>) -> U,
    {
        Map::new(self, f)
    }

    #[must_use]
    pub fn collect<'a, C>(&'a self) -> C
    where
        S::Cursor: 'a,
        S::Elem: Clone,
        <S::Cursor as Cursor>::Item<'a>: Borrow<S::Elem>,
        C: FromArray<S::Elem>,
    {
        collect_mapped_array(self, |item| item.borrow().clone())
    }
}

impl<'a, S: CursorStorage, L: Layout> IntoIterator for &'a ArrayBase<S, L>
where
    S::Cursor: 'a,
{
    type Item = <S::Cursor as Cursor>::Item<'a>;
    type IntoIter = OffsetIter<'a, S, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<S: MutAccess, L: Layout> ArrayBase<S, L> {
    #[must_use]
    pub fn get_mut(&mut self, index: &L::Index) -> Option<&mut S::Elem> {
        let offset = self.layout.offset(index)?;
        let position = self.storage.displace(self.zero_position, offset)?;
        self.storage.get_mut(position)
    }
}

impl<S: Storage, L: Layout> Ranked for ArrayBase<S, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.layout.ndim()
    }
}

impl<S: Storage, L: Layout> IndexSpace for ArrayBase<S, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.layout.shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.layout.contains(index)
    }
}

fn validate_storage_layout<S: Storage, L: Layout>(
    storage: &S,
    layout: &L,
    zero_position: usize,
) -> Option<()> {
    validate_nonzero_axis_product(layout.shape())?;

    if let Some((min, max)) = layout.offset_bounds() {
        let element_span = element_span(min, max)?;
        validate_byte_span::<S::Elem>(element_span)?;
    }

    if layout.shape().iter_lens().any(|len| len == 0) {
        storage.displace(zero_position, 0)?;
        return Some(());
    }

    for offset in layout.offsets() {
        let position = storage.displace(zero_position, offset)?;
        if !storage.contains_position(position) {
            return None;
        }
    }

    Some(())
}

fn validate_nonzero_axis_product<S: Shape + ?Sized>(shape: &S) -> Option<()> {
    let mut product = 1_usize;
    for len in shape.iter_lens() {
        if len != 0 {
            product = product.checked_mul(len)?;
            if product > isize::MAX.unsigned_abs() {
                return None;
            }
        }
    }
    Some(())
}

fn element_span(min: isize, max: isize) -> Option<usize> {
    let span = max.checked_sub(min)?;
    usize::try_from(span).ok()
}

fn validate_byte_span<T>(element_span: usize) -> Option<()> {
    let byte_span = element_span.checked_mul(size_of::<T>())?;
    (byte_span <= isize::MAX.unsigned_abs()).then_some(())
}
