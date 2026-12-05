use crate::{IndexSpace, Ranked, Strides};

pub trait Layout: IndexSpace {
    type Offsets<'a>: Iterator<Item = isize>
    where
        Self: 'a;

    #[must_use]
    fn offset(&self, index: &Self::Index) -> Option<isize>;

    #[must_use]
    fn offset_unchecked(&self, index: &Self::Index) -> isize;

    #[must_use]
    fn offset_bounds(&self) -> Option<(isize, isize)>;

    #[must_use]
    fn is_unique(&self) -> bool;

    #[must_use]
    fn forward_contiguous_len(&self) -> Option<usize> {
        None
    }

    fn offsets(&self) -> Self::Offsets<'_>;
}

pub trait Strided: Layout {
    type Strides: Strides<NDim = <Self::Shape as Ranked>::NDim>;

    #[must_use]
    fn strides(&self) -> &Self::Strides;
}
