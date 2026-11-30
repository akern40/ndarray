use core::mem::size_of;

use nd_layout::StridedLayout;
use nd_layout::{IndexSpace, Layout, Ranked, Shape};
use nd_storage::{ContiguousMemory, MutAccess, RefAccess, Storage};

use crate::{OffsetIter, StridedIter};

#[derive(Debug, Clone, Copy)]
pub struct ArrayBase<S: Storage, L: Layout> {
    storage: S,
    layout: L,
    zero_position: S::Position,
}

impl<S: Storage, L: Layout> ArrayBase<S, L> {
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
    pub const fn zero_position(&self) -> &S::Position {
        &self.zero_position
    }

    #[must_use]
    pub fn into_parts(self) -> (S, L, S::Position) {
        (self.storage, self.layout, self.zero_position)
    }
}

impl<S: RefAccess, L: Layout> ArrayBase<S, L> {
    #[must_use]
    pub fn try_compose(storage: S, layout: L, zero_position: S::Position) -> Option<Self> {
        validate_storage_layout(&storage, &layout, &zero_position)?;
        Some(Self {
            storage,
            layout,
            zero_position,
        })
    }

    #[must_use]
    pub fn get(&self, index: &L::Index) -> Option<&S::Elem> {
        let offset = self.layout.offset(index)?;
        let position = self.storage.displace(&self.zero_position, offset)?;
        self.storage.get(&position)
    }

    #[must_use]
    pub fn positional_iter(&self) -> OffsetIter<'_, S, L> {
        OffsetIter::new(self)
    }
}

impl<S: ContiguousMemory, const N: usize> ArrayBase<S, StridedLayout<N>> {
    #[must_use]
    pub fn iter(&self) -> StridedIter<'_, S::Elem, N> {
        StridedIter::new(self.storage.as_slice(), &self.layout, self.zero_position)
    }
}

impl<'a, S: ContiguousMemory, const N: usize> IntoIterator for &'a ArrayBase<S, StridedLayout<N>> {
    type Item = &'a S::Elem;
    type IntoIter = StridedIter<'a, S::Elem, N>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<S: MutAccess, L: Layout> ArrayBase<S, L> {
    #[must_use]
    pub fn get_mut(&mut self, index: &L::Index) -> Option<&mut S::Elem> {
        let offset = self.layout.offset(index)?;
        let position = self.storage.displace(&self.zero_position, offset)?;
        self.storage.get_mut(&position)
    }
}

impl<S: Storage, L: Layout> Ranked for ArrayBase<S, L> {
    type NDim = <L::Shape as Ranked>::NDim;

    fn ndim(&self) -> usize {
        self.layout.shape().ndim()
    }
}

impl<S: Storage, L: Layout> IndexSpace for ArrayBase<S, L> {
    type Shape = L::Shape;
    type Index = L::Index;
    type Indices<'a>
        = L::Indices<'a>
    where
        Self: 'a;

    fn shape(&self) -> &Self::Shape {
        self.layout.shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.layout.contains(index)
    }

    fn indices(&self) -> Self::Indices<'_> {
        self.layout.indices()
    }
}

fn validate_storage_layout<S: RefAccess, L: Layout>(
    storage: &S,
    layout: &L,
    zero_position: &S::Position,
) -> Option<()> {
    validate_nonzero_axis_product(layout.shape())?;

    if let Some((min, max)) = layout.offset_bounds() {
        let element_span = element_span(min, max)?;
        validate_byte_span::<S::Elem>(element_span)?;
    }

    if layout.shape().iter().any(|len| len == 0) {
        storage.displace(zero_position, 0)?;
        return Some(());
    }

    for index in layout.indices() {
        let offset = layout.offset(&index)?;
        let position = storage.displace(zero_position, offset)?;
        storage.get(&position)?;
    }

    Some(())
}

fn validate_nonzero_axis_product<S: Shape + ?Sized>(shape: &S) -> Option<()> {
    let mut product = 1_usize;
    for len in shape.iter() {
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
