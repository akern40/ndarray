#![no_std]

extern crate alloc;

use alloc::vec::Vec;

use nd_storage::{IntoElements, MutAccess, PositionSpace, RefAccess, RefRunAccess, Storage};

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

#[derive(Debug)]
pub struct PagedStorage<T> {
    pages: Vec<Vec<T>>,
    page_len: usize,
    len: usize,
}

impl<T> PagedStorage<T> {
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub const fn page_len(&self) -> usize {
        self.page_len
    }

    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    #[must_use]
    pub fn contiguous_len(&self, position: usize) -> Option<usize> {
        if position > self.len {
            return None;
        }
        if position == self.len {
            return Some(0);
        }

        let offset = position.checked_rem(self.page_len)?;
        let page_remaining = self.page_len.checked_sub(offset)?;
        let len_remaining = self.len.checked_sub(position)?;
        Some(page_remaining.min(len_remaining))
    }

    #[must_use]
    pub fn slice(&self, start: usize, len: usize) -> Option<&[T]> {
        if len > self.contiguous_len(start)? {
            return None;
        }
        if len == 0 {
            return Some(&[]);
        }

        let (page, offset) = self.page_index(start)?;
        let end = offset.checked_add(len)?;
        self.pages.get(page)?.get(offset..end)
    }

    #[must_use]
    pub fn slice_mut(&mut self, start: usize, len: usize) -> Option<&mut [T]> {
        if len > self.contiguous_len(start)? {
            return None;
        }
        if len == 0 {
            return Some(&mut []);
        }

        let (page, offset) = self.page_index(start)?;
        let end = offset.checked_add(len)?;
        self.pages.get_mut(page)?.get_mut(offset..end)
    }

    fn page_index(&self, position: usize) -> Option<(usize, usize)> {
        if position >= self.len {
            return None;
        }
        Some((
            position.checked_div(self.page_len)?,
            position.checked_rem(self.page_len)?,
        ))
    }
}

impl<T: Clone> PagedStorage<T> {
    #[must_use]
    pub fn new_filled(len: usize, page_len: usize, value: T) -> Option<Self> {
        if page_len == 0 {
            return None;
        }

        let quotient = len.checked_div(page_len)?;
        let remainder = len.checked_rem(page_len)?;
        let page_count = if remainder == 0 {
            quotient
        } else {
            quotient.checked_add(1)?
        };

        let mut pages = Vec::with_capacity(page_count);
        let mut remaining = len;
        for _ in 0..page_count {
            let current_len = remaining.min(page_len);
            let mut page = Vec::with_capacity(page_len);
            page.resize(current_len, value.clone());
            pages.push(page);
            remaining = remaining.checked_sub(current_len)?;
        }

        Some(Self {
            pages,
            page_len,
            len,
        })
    }
}

impl<T> Storage for PagedStorage<T> {
    type Elem = T;
}

impl<T> RefAccess for PagedStorage<T> {
    type Ref<'s>
        = &'s T
    where
        Self: 's;

    fn get(&self, position: &Self::Position) -> Option<Self::Ref<'_>> {
        let (page, offset) = self.page_index(*position)?;
        self.pages.get(page)?.get(offset)
    }
}

impl<T> RefRunAccess for PagedStorage<T> {
    type Run<'a>
        = &'a [T]
    where
        Self: 'a;

    fn run<'a>(&'a self, position: &Self::Position, len: usize) -> Option<Self::Run<'a>> {
        let available = self.contiguous_len(*position)?;
        let len = len.min(available);
        if len == 0 {
            return Some(&[]);
        }
        let (page, offset) = self.page_index(*position)?;
        let end = offset.checked_add(len)?;
        self.pages.get(page)?.get(offset..end)
    }
}

impl<T> MutAccess for PagedStorage<T> {
    type Mut<'s>
        = &'s mut T
    where
        Self: 's;

    fn get_mut(&mut self, position: &Self::Position) -> Option<Self::Mut<'_>> {
        let (page, offset) = self.page_index(*position)?;
        self.pages.get_mut(page)?.get_mut(offset)
    }
}

impl<T> IntoElements for PagedStorage<T> {
    type Elements = core::iter::Flatten<alloc::vec::IntoIter<Vec<T>>>;

    fn into_elements(self) -> Self::Elements {
        self.pages.into_iter().flatten()
    }
}

impl<T> PositionSpace for PagedStorage<T> {
    type Position = usize;

    fn displace(&self, position: &Self::Position, offset: isize) -> Option<Self::Position> {
        displace_in_linear_space(*position, offset, self.len())
    }
}

#[cfg(test)]
mod tests {
    use nd_storage::{IntoElements, MutAccess, PositionSpace, RefAccess, RefRunAccess};

    use crate::PagedStorage;

    #[test]
    fn construction_rejects_zero_page_length() {
        assert!(PagedStorage::new_filled(4, 0, 10).is_none());
    }

    #[test]
    fn positions_resolve_across_pages() {
        let storage = PagedStorage::new_filled(7, 3, 10).unwrap();

        assert_eq!(storage.len(), 7);
        assert_eq!(storage.page_count(), 3);
        assert_eq!(storage.get(&0), Some(&10));
        assert_eq!(storage.get(&2), Some(&10));
        assert_eq!(storage.get(&3), Some(&10));
        assert_eq!(storage.get(&6), Some(&10));
        assert_eq!(storage.get(&7), None);
    }

    #[test]
    fn mutable_positions_resolve_across_pages() {
        let mut storage = PagedStorage::new_filled(7, 3, 10).unwrap();

        if let Some(value) = storage.get_mut(&4) {
            *value = 40;
        }

        assert_eq!(storage.get(&4), Some(&40));
        assert!(storage.get_mut(&7).is_none());
    }

    #[test]
    fn displacement_tracks_positions_including_the_boundary() {
        let storage = PagedStorage::new_filled(7, 3, 10).unwrap();

        assert_eq!(storage.displace(&2, 2), Some(4));
        assert_eq!(storage.displace(&2, 5), Some(7));
        assert_eq!(storage.displace(&2, 6), None);
        assert_eq!(storage.displace(&8, 0), None);
        assert_eq!(storage.get(&7), None);
    }

    #[test]
    fn contiguous_len_stops_at_page_boundaries() {
        let storage = PagedStorage::new_filled(7, 3, 10).unwrap();

        assert_eq!(storage.contiguous_len(0), Some(3));
        assert_eq!(storage.contiguous_len(1), Some(2));
        assert_eq!(storage.contiguous_len(3), Some(3));
        assert_eq!(storage.contiguous_len(5), Some(1));
        assert_eq!(storage.contiguous_len(6), Some(1));
        assert_eq!(storage.contiguous_len(7), Some(0));
        assert_eq!(storage.contiguous_len(8), None);
    }

    #[test]
    fn short_runs_stop_at_page_boundaries() {
        let storage = PagedStorage::new_filled(7, 3, 10).unwrap();

        assert_eq!(storage.run(&1, 4).unwrap().len(), 2);
        assert_eq!(storage.run(&3, 4).unwrap().len(), 3);
        assert_eq!(storage.run(&5, 4).unwrap().len(), 1);
        assert_eq!(storage.run(&7, 4).unwrap().len(), 0);
        assert!(storage.run(&8, 4).is_none());
    }

    #[test]
    fn slices_do_not_cross_page_boundaries() {
        let storage = PagedStorage::new_filled(7, 3, 10).unwrap();

        assert_eq!(storage.slice(1, 2), Some(&[10, 10][..]));
        assert_eq!(storage.slice(1, 3), None);
        assert_eq!(storage.slice(3, 3), Some(&[10, 10, 10][..]));
        assert_eq!(storage.slice(5, 2), None);
        assert_eq!(storage.slice(6, 1), Some(&[10][..]));
    }

    #[test]
    fn empty_slices_are_available_at_boundaries() {
        let storage = PagedStorage::new_filled(7, 3, 10).unwrap();

        assert_eq!(storage.slice(0, 0), Some(&[][..]));
        assert_eq!(storage.slice(7, 0), Some(&[][..]));
        assert_eq!(storage.slice(8, 0), None);
    }

    #[test]
    fn mutable_slices_do_not_cross_page_boundaries() {
        let mut storage = PagedStorage::new_filled(7, 3, 10).unwrap();

        assert!(storage.slice_mut(1, 3).is_none());
        if let Some(slice) = storage.slice_mut(3, 3) {
            assert_eq!(slice.len(), 3);
            slice[0] = 30;
            slice[2] = 50;
        }

        assert_eq!(storage.get(&3), Some(&30));
        assert_eq!(storage.get(&5), Some(&50));
    }

    #[test]
    fn empty_storage_has_boundary_but_no_elements() {
        let storage = PagedStorage::new_filled(0, 3, 10).unwrap();

        assert_eq!(storage.len(), 0);
        assert_eq!(storage.page_count(), 0);
        assert_eq!(storage.get(&0), None);
        assert_eq!(storage.contiguous_len(0), Some(0));
        assert_eq!(storage.slice(0, 0), Some(&[][..]));
        assert_eq!(storage.contiguous_len(1), None);
    }
    #[test]
    fn consumption_yields_each_element_in_storage_order() {
        let mut storage = PagedStorage::new_filled(7, 3, 0).unwrap();
        for position in 0..7 {
            if let Some(value) = storage.get_mut(&position) {
                *value = position * 10;
            }
        }

        assert!(storage.into_elements().eq([0, 10, 20, 30, 40, 50, 60]));
    }
}
