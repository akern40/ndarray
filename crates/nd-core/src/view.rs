use nd_layout::Layout;

use crate::array::{ArrayAxis, ArrayBase};
use crate::storage::{SliceStorage, SliceStorageMut};

pub type SliceView<'a, T, L> = ArrayBase<SliceStorage<'a, T>, L>;
pub type SliceViewAxis<'a, T, L> = ArrayAxis<SliceStorage<'a, T>, L>;
pub type SliceViewMut<'a, T, L> = ArrayBase<SliceStorageMut<'a, T>, L>;
pub type SliceViewMutAxis<'a, T, L> = ArrayAxis<SliceStorageMut<'a, T>, L>;

impl<'a, T, L: Layout> ArrayBase<SliceStorage<'a, T>, L> {
    #[must_use]
    pub fn try_new(data: &'a [T], layout: L, origin: usize) -> Option<Self> {
        let storage = SliceStorage::new(data);
        Self::try_compose(storage, layout, origin)
    }

    #[must_use]
    pub fn forward_slice(&self) -> Option<&'a [T]> {
        let len = self.layout.forward_contiguous_len()?;
        self.storage.slice(self.zero_position, len)
    }

    #[must_use]
    pub fn forward_iter(&self) -> Option<core::slice::Iter<'a, T>> {
        self.forward_slice().map(|slice| slice.iter())
    }

    #[must_use]
    pub const fn origin(&self) -> usize {
        self.zero_position
    }
}

impl<'a, T, L: Layout> ArrayBase<SliceStorageMut<'a, T>, L> {
    #[must_use]
    pub fn try_new(data: &'a mut [T], layout: L, origin: usize) -> Option<Self> {
        let storage = SliceStorageMut::new(data);
        if layout.offset_bounds().is_some() && !layout.is_unique() {
            return None;
        }
        Self::try_compose(storage, layout, origin)
    }

    #[must_use]
    pub fn forward_slice(&self) -> Option<&[T]> {
        let len = self.layout.forward_contiguous_len()?;
        self.storage.slice(self.zero_position, len)
    }

    #[must_use]
    pub fn forward_slice_mut(&mut self) -> Option<&mut [T]> {
        let len = self.layout.forward_contiguous_len()?;
        self.storage.slice_mut(self.zero_position, len)
    }

    #[must_use]
    pub fn forward_iter_mut(&mut self) -> Option<core::slice::IterMut<'_, T>> {
        self.forward_slice_mut().map(|slice| slice.iter_mut())
    }

    #[must_use]
    pub const fn origin(&self) -> usize {
        self.zero_position
    }

    #[must_use]
    pub fn into_view(self) -> SliceView<'a, T, L> {
        let ArrayBase {
            storage,
            layout,
            zero_position,
        } = self;
        ArrayBase::new_unchecked(storage.into_shared(), layout, zero_position)
    }
}
