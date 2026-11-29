use nd_core::{ArrayAxis, ArrayBase};
use nd_layout::Layout;
use nd_slice_storage::{SliceStorage, SliceStorageMut};

pub type SliceView<'a, T, L> = ArrayBase<SliceStorage<'a, T>, L>;
pub type SliceViewAxis<'a, T, L> = ArrayAxis<SliceStorage<'a, T>, L>;
pub type SliceViewMut<'a, T, L> = ArrayBase<SliceStorageMut<'a, T>, L>;
pub type SliceViewMutAxis<'a, T, L> = ArrayAxis<SliceStorageMut<'a, T>, L>;

pub trait SliceViewExt<'a, T, L: Layout>: Sized {
    fn try_new(data: &'a [T], layout: L, origin: usize) -> Option<Self>;
    fn forward_slice(&self) -> Option<&'a [T]>;
    fn forward_iter(&self) -> Option<core::slice::Iter<'a, T>>;
    fn origin(&self) -> usize;
}

impl<'a, T, L: Layout> SliceViewExt<'a, T, L> for ArrayBase<SliceStorage<'a, T>, L> {
    fn try_new(data: &'a [T], layout: L, origin: usize) -> Option<Self> {
        let storage = SliceStorage::new(data);
        Self::try_compose(storage, layout, origin)
    }

    fn forward_slice(&self) -> Option<&'a [T]> {
        let len = self.layout().forward_contiguous_len()?;
        self.storage().slice(*self.zero_position(), len)
    }

    fn forward_iter(&self) -> Option<core::slice::Iter<'a, T>> {
        self.forward_slice().map(|slice| slice.iter())
    }

    fn origin(&self) -> usize {
        *self.zero_position()
    }
}

pub trait SliceViewMutExt<'a, T, L: Layout>: Sized {
    fn try_new(data: &'a mut [T], layout: L, origin: usize) -> Option<Self>;
    fn forward_slice(&self) -> Option<&[T]>;
    fn forward_slice_mut(&mut self) -> Option<&mut [T]>;
    fn forward_iter_mut(&mut self) -> Option<core::slice::IterMut<'_, T>>;
    fn origin(&self) -> usize;
    fn into_view(self) -> SliceView<'a, T, L>;
}

impl<'a, T, L: Layout> SliceViewMutExt<'a, T, L> for ArrayBase<SliceStorageMut<'a, T>, L> {
    fn try_new(data: &'a mut [T], layout: L, origin: usize) -> Option<Self> {
        let storage = SliceStorageMut::new(data);
        if layout.offset_bounds().is_some() && !layout.is_unique() {
            return None;
        }
        Self::try_compose(storage, layout, origin)
    }

    fn forward_slice(&self) -> Option<&[T]> {
        let len = self.layout().forward_contiguous_len()?;
        self.storage().slice(*self.zero_position(), len)
    }

    fn forward_slice_mut(&mut self) -> Option<&mut [T]> {
        let len = self.layout().forward_contiguous_len()?;
        let origin = *self.zero_position();
        self.storage_mut().slice_mut(origin, len)
    }

    fn forward_iter_mut(&mut self) -> Option<core::slice::IterMut<'_, T>> {
        self.forward_slice_mut().map(|slice| slice.iter_mut())
    }

    fn origin(&self) -> usize {
        *self.zero_position()
    }

    fn into_view(self) -> SliceView<'a, T, L> {
        let (storage, layout, zero_position) = self.into_parts();
        let Some(view) = SliceView::try_compose(storage.into_shared(), layout, zero_position)
        else {
            unreachable!()
        };
        view
    }
}
