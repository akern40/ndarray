use crate::IndexSpace;

pub unsafe trait Layout: IndexSpace {
    type Offsets<'a>: Iterator<Item = isize>
    where
        Self: 'a;

    type IntoOffsets: Iterator<Item = isize>;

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

    #[must_use]
    fn axis_stride(&self, _axis: usize) -> Option<isize> {
        None
    }

    fn offsets(&self) -> Self::Offsets<'_>;

    fn into_offsets(self) -> Self::IntoOffsets
    where
        Self: Sized;

    #[inline]
    fn fold_ordered_runs<B, F>(&self, init: B, mut f: F) -> B
    where
        F: FnMut(B, isize, usize, isize) -> B,
    {
        self.offsets()
            .fold(init, |acc, offset| f(acc, offset, 1, 1))
    }

    #[inline]
    fn fold_unordered_runs<B, F>(&self, init: B, f: F) -> B
    where
        F: FnMut(B, isize, usize, isize) -> B,
    {
        self.fold_ordered_runs(init, f)
    }
}
