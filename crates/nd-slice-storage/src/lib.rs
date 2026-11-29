#![no_std]

use nd_storage::{MutAccess, PositionSpace, RefAccess, RefRunAccess, Storage};

fn displace_in_linear_space(position: usize, offset: isize, len: usize) -> Option<usize> {
    if position > len {
        return None;
    }
    let position = if offset >= 0 {
        position.checked_add(usize::try_from(offset).ok()?)
    } else {
        position.checked_sub(offset.unsigned_abs())
    }?;
    (position <= len).then_some(position)
}

#[derive(Debug, Clone, Copy)]
pub struct SliceStorage<'a, T> {
    data: &'a [T],
}

impl<'a, T> SliceStorage<'a, T> {
    #[must_use]
    pub const fn new(data: &'a [T]) -> Self {
        Self { data }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[must_use]
    pub fn slice(&self, start: usize, len: usize) -> Option<&'a [T]> {
        let end = start.checked_add(len)?;
        let data = self.data;
        data.get(start..end)
    }
}

impl<T> Storage for SliceStorage<'_, T> {
    type Elem = T;
}

impl<'a, T> RefAccess for SliceStorage<'a, T> {
    type Ref<'s>
        = &'a T
    where
        Self: 's;

    fn get(&self, position: &Self::Position) -> Option<Self::Ref<'_>> {
        let data = self.data;
        data.get(*position)
    }
}

impl<T> PositionSpace for SliceStorage<'_, T> {
    type Position = usize;

    fn displace(&self, position: &Self::Position, offset: isize) -> Option<Self::Position> {
        displace_in_linear_space(*position, offset, self.len())
    }
}

#[derive(Debug)]
pub struct SliceStorageMut<'a, T> {
    data: &'a mut [T],
}

impl<'a, T> SliceStorageMut<'a, T> {
    #[must_use]
    pub const fn new(data: &'a mut [T]) -> Self {
        Self { data }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[must_use]
    pub fn slice(&self, start: usize, len: usize) -> Option<&[T]> {
        let end = start.checked_add(len)?;
        self.data.get(start..end)
    }

    #[must_use]
    pub fn slice_mut(&mut self, start: usize, len: usize) -> Option<&mut [T]> {
        let end = start.checked_add(len)?;
        self.data.get_mut(start..end)
    }

    #[must_use]
    pub fn into_shared(self) -> SliceStorage<'a, T> {
        SliceStorage::new(self.data)
    }
}

impl<'data, T> RefRunAccess for SliceStorage<'data, T> {
    type Run<'a>
        = &'data [T]
    where
        Self: 'a;

    fn run<'a>(&'a self, position: &Self::Position, len: usize) -> Option<Self::Run<'a>> {
        let available = self.len().checked_sub(*position)?;
        let len = len.min(available);
        self.slice(*position, len)
    }
}

impl<T> Storage for SliceStorageMut<'_, T> {
    type Elem = T;
}

impl<T> RefAccess for SliceStorageMut<'_, T> {
    type Ref<'s>
        = &'s T
    where
        Self: 's;

    fn get(&self, position: &Self::Position) -> Option<Self::Ref<'_>> {
        self.data.get(*position)
    }
}

impl<T> RefRunAccess for SliceStorageMut<'_, T> {
    type Run<'a>
        = &'a [T]
    where
        Self: 'a;

    fn run<'a>(&'a self, position: &Self::Position, len: usize) -> Option<Self::Run<'a>> {
        let available = self.len().checked_sub(*position)?;
        let len = len.min(available);
        self.slice(*position, len)
    }
}

impl<T> MutAccess for SliceStorageMut<'_, T> {
    type Mut<'s>
        = &'s mut T
    where
        Self: 's;

    fn get_mut(&mut self, position: &Self::Position) -> Option<Self::Mut<'_>> {
        self.data.get_mut(*position)
    }
}

impl<T> PositionSpace for SliceStorageMut<'_, T> {
    type Position = usize;

    fn displace(&self, position: &Self::Position, offset: isize) -> Option<Self::Position> {
        displace_in_linear_space(*position, offset, self.len())
    }
}

#[cfg(test)]
mod tests {
    use super::{SliceStorage, SliceStorageMut};
    use nd_storage::{MutAccess, PositionSpace, RefAccess, RefRunAccess};

    fn displace_position(position: usize, offset: isize) -> Option<usize> {
        if offset >= 0 {
            position.checked_add(usize::try_from(offset).ok()?)
        } else {
            position.checked_sub(offset.unsigned_abs())
        }
    }

    #[test]
    fn displacement_is_checked() {
        let data = [10, 20, 30];
        let storage = SliceStorage::new(&data);

        assert_eq!(storage.displace(&1, 1), Some(2));
        assert_eq!(storage.displace(&1, -1), Some(0));
        assert_eq!(storage.displace(&2, 1), Some(3));
        assert_eq!(storage.displace(&2, 2), None);
        assert_eq!(storage.displace(&4, 0), None);
        assert_eq!(storage.displace(&0, -1), None);
        assert_eq!(storage.displace(&usize::MAX, 1), None);
    }

    #[test]
    fn shared_slice_access_is_position_based() {
        let data = [10, 20, 30];
        let storage = SliceStorage::new(&data);

        assert_eq!(storage.len(), 3);
        assert_eq!(storage.get(&1), Some(&20));
        assert_eq!(storage.get(&3), None);
        assert_eq!(storage.slice(1, 2), Some(&data[1..3]));
        assert_eq!(storage.slice(2, 2), None);
    }

    #[test]
    fn mutable_slice_access_is_position_based() {
        let mut data = [10, 20, 30];
        let mut storage = SliceStorageMut::new(&mut data);

        assert_eq!(storage.len(), 3);
        assert_eq!(storage.get(&1), Some(&20));
        if let Some(value) = storage.get_mut(&1) {
            *value = 40;
        }
        assert_eq!(storage.get(&1), Some(&40));
        assert!(storage.get_mut(&3).is_none());
    }

    #[test]
    fn mutable_slice_ranges_are_checked() {
        let mut data = [10, 20, 30];
        let mut storage = SliceStorageMut::new(&mut data);

        assert_eq!(storage.slice(1, 2), Some(&[20, 30][..]));
        if let Some(slice) = storage.slice_mut(1, 2) {
            slice[0] = 40;
        }
        assert_eq!(storage.slice(1, 2), Some(&[40, 30][..]));
        assert!(storage.slice_mut(2, 2).is_none());
    }

    #[test]
    fn mutable_storage_converts_to_shared_storage() {
        let mut data = [10, 20, 30];
        let storage = SliceStorageMut::new(&mut data).into_shared();

        assert_eq!(storage.len(), 3);
        assert_eq!(storage.get(&2), Some(&30));
    }

    #[derive(Debug, PartialEq, Eq)]
    struct PagePosition {
        page: usize,
        offset: usize,
    }

    struct Pages {
        page_len: usize,
        page_count: usize,
    }

    impl Pages {
        fn len(&self) -> Option<usize> {
            self.page_len.checked_mul(self.page_count)
        }

        fn linear(&self, position: &PagePosition) -> Option<usize> {
            if self.page_len == 0 || position.offset >= self.page_len {
                return None;
            }
            let linear = position
                .page
                .checked_mul(self.page_len)?
                .checked_add(position.offset)?;
            (linear <= self.len()?).then_some(linear)
        }
    }

    impl PositionSpace for Pages {
        type Position = PagePosition;

        fn displace(&self, position: &Self::Position, offset: isize) -> Option<Self::Position> {
            let linear = self.linear(position)?;
            let linear = displace_position(linear, offset)?;
            if linear > self.len()? {
                return None;
            }
            Some(PagePosition {
                page: linear.checked_div(self.page_len)?,
                offset: linear.checked_rem(self.page_len)?,
            })
        }
    }

    #[test]
    fn position_spaces_control_position_representation() {
        let pages = Pages {
            page_len: 4,
            page_count: 3,
        };
        let position = PagePosition { page: 1, offset: 3 };

        assert_eq!(
            pages.displace(&position, 2),
            Some(PagePosition { page: 2, offset: 1 })
        );
        assert_eq!(
            pages.displace(&position, -7),
            Some(PagePosition { page: 0, offset: 0 })
        );
        assert_eq!(
            pages.displace(&position, 5),
            Some(PagePosition { page: 3, offset: 0 })
        );
        assert_eq!(pages.displace(&position, 6), None);
        assert_eq!(pages.displace(&position, -8), None);
        assert_eq!(
            pages.displace(&PagePosition { page: 1, offset: 4 }, 0),
            None
        );
    }
    fn cloned_at<S>(storage: &S, position: usize) -> Option<S::Elem>
    where
        S: RefAccess<Position = usize>,
        S::Elem: Clone,
    {
        storage.get(&position).map(|value| (*value).clone())
    }

    #[test]
    fn shared_slice_references_use_the_backing_lifetime() {
        let data = [10, 20, 30];
        let value = {
            let storage = SliceStorage::new(&data);
            let Some(value) = RefAccess::get(&storage, &1) else {
                unreachable!()
            };
            value
        };

        assert_eq!(*value, 20);
    }

    #[test]
    fn short_runs_end_at_the_slice_boundary() {
        let data = [10, 20, 30];
        let storage = SliceStorage::new(&data);

        assert_eq!(storage.run(&1, 5).unwrap().len(), 2);
        assert_eq!(storage.run(&3, 5).unwrap().len(), 0);
        assert!(storage.run(&4, 5).is_none());
    }

    #[test]
    fn generic_access_works_for_borrowed_slice_storage() {
        let data = [10, 20, 30];
        let shared = SliceStorage::new(&data);
        assert_eq!(cloned_at(&shared, 1), Some(20));
        assert_eq!(cloned_at(&shared, 3), None);

        let mutable_data = &mut [10, 20, 30];
        let mutable = SliceStorageMut::new(mutable_data);
        assert_eq!(cloned_at(&mutable, 2), Some(30));
    }

    fn replace_at<S>(storage: &mut S, position: usize, value: S::Elem) -> bool
    where
        S: MutAccess<Position = usize>,
    {
        if let Some(mut target) = storage.get_mut(&position) {
            *target = value;
            true
        } else {
            false
        }
    }

    #[test]
    fn generic_mutable_access_works_for_borrowed_slices() {
        let data = &mut [10, 20, 30];
        let mut storage = SliceStorageMut::new(data);

        assert!(replace_at(&mut storage, 1, 40));
        assert!(!replace_at(&mut storage, 3, 50));
        assert_eq!(storage.get(&1).copied(), Some(40));
    }
}
