#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::ShapeDyn;
use crate::{Ranked, Shape, ShapeN};

pub trait IndexSpace: Ranked {
    type Shape: Shape<NDim = Self::NDim>;
    type Index: ?Sized;

    #[must_use]
    fn shape(&self) -> &Self::Shape;

    #[must_use]
    fn contains(&self, index: &Self::Index) -> bool;
}

pub trait IndexOwned: IndexSpace<Shape = Self> + Shape + Clone {
    type OwnedIndex;

    #[must_use]
    fn zero_index(&self) -> Self::OwnedIndex;

    #[must_use]
    fn index_as_mut_slice(owned: &mut Self::OwnedIndex) -> &mut [usize];

    #[must_use]
    fn index_ref(owned: &Self::OwnedIndex) -> &Self::Index;

    #[must_use]
    fn own_index(index: &Self::Index) -> Self::OwnedIndex;

    #[must_use]
    fn index_as_slice(index: &Self::Index) -> &[usize];
}

impl<const N: usize> IndexSpace for ShapeN<N> {
    type Shape = Self;
    type Index = [usize; N];

    fn shape(&self) -> &Self::Shape {
        self
    }

    fn contains(&self, index: &Self::Index) -> bool {
        index
            .iter()
            .zip(self.as_array())
            .all(|(position, len)| *position < *len)
    }
}

impl<const N: usize> IndexOwned for ShapeN<N> {
    type OwnedIndex = [usize; N];

    #[inline]
    fn zero_index(&self) -> Self::OwnedIndex {
        [0; N]
    }

    #[inline]
    fn index_as_mut_slice(owned: &mut Self::OwnedIndex) -> &mut [usize] {
        owned.as_mut_slice()
    }

    #[inline]
    fn index_ref(owned: &Self::OwnedIndex) -> &Self::Index {
        owned
    }

    #[inline]
    fn own_index(index: &Self::Index) -> Self::OwnedIndex {
        *index
    }

    #[inline]
    fn index_as_slice(index: &Self::Index) -> &[usize] {
        index.as_slice()
    }
}

#[cfg(feature = "alloc")]
impl IndexSpace for ShapeDyn {
    type Shape = Self;
    type Index = [usize];

    fn shape(&self) -> &Self::Shape {
        self
    }

    fn contains(&self, index: &Self::Index) -> bool {
        index.len() == self.ndim()
            && index
                .iter()
                .zip(self.as_slice())
                .all(|(position, len)| *position < *len)
    }
}

#[cfg(feature = "alloc")]
impl IndexOwned for ShapeDyn {
    type OwnedIndex = Vec<usize>;

    #[inline]
    fn zero_index(&self) -> Self::OwnedIndex {
        alloc::vec![0; self.ndim()]
    }

    #[inline]
    fn index_as_mut_slice(owned: &mut Self::OwnedIndex) -> &mut [usize] {
        owned.as_mut_slice()
    }

    #[inline]
    fn index_ref(owned: &Self::OwnedIndex) -> &Self::Index {
        owned.as_slice()
    }

    #[inline]
    fn own_index(index: &Self::Index) -> Self::OwnedIndex {
        index.to_vec()
    }

    #[inline]
    fn index_as_slice(index: &Self::Index) -> &[usize] {
        index
    }
}
