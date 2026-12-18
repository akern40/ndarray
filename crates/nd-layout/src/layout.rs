use crate::{IndexSpace, Order, Ranked, Shape};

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

    fn offsets(&self, order: Order) -> Self::Offsets<'_>;

    fn into_offsets(self, order: Order) -> Self::IntoOffsets
    where
        Self: Sized;

    #[inline]
    fn fold_ordered_runs<B, F>(&self, order: Order, init: B, mut f: F) -> B
    where
        F: FnMut(B, isize, usize, isize) -> B,
    {
        self.offsets(order)
            .fold(init, |acc, offset| f(acc, offset, 1, 1))
    }

    fn fold_unordered_runs<B, F>(&self, init: B, f: F) -> B
    where
        F: FnMut(B, isize, usize, isize) -> B;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DensePlacement<L> {
    layout: L,
}

impl<L: Layout> DensePlacement<L> {
    #[must_use]
    pub fn try_new(layout: L) -> Option<Self> {
        let len = layout.shape().size()?;
        if len == 0 {
            return Some(Self { layout });
        }
        let max = isize::try_from(len - 1).ok()?;
        (layout.is_unique() && layout.offset_bounds() == Some((0, max))).then_some(Self { layout })
    }

    #[must_use]
    pub const unsafe fn new_unchecked(layout: L) -> Self {
        Self { layout }
    }

    #[must_use]
    pub const fn layout(&self) -> &L {
        &self.layout
    }

    #[must_use]
    pub fn into_inner(self) -> L {
        self.layout
    }
}

impl<L: Layout> Ranked for DensePlacement<L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.layout.ndim()
    }
}

impl<L: Layout> IndexSpace for DensePlacement<L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.layout.shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.layout.contains(index)
    }
}

unsafe impl<L: Layout> Layout for DensePlacement<L> {
    type Offsets<'a>
        = L::Offsets<'a>
    where
        Self: 'a;
    type IntoOffsets = L::IntoOffsets;

    fn offset(&self, index: &Self::Index) -> Option<isize> {
        self.layout.offset(index)
    }

    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        self.layout.offset_unchecked(index)
    }

    fn offset_bounds(&self) -> Option<(isize, isize)> {
        self.layout.offset_bounds()
    }

    fn is_unique(&self) -> bool {
        self.layout.is_unique()
    }

    fn forward_contiguous_len(&self) -> Option<usize> {
        self.layout.forward_contiguous_len()
    }

    fn axis_stride(&self, axis: usize) -> Option<isize> {
        self.layout.axis_stride(axis)
    }

    fn offsets(&self, order: Order) -> Self::Offsets<'_> {
        self.layout.offsets(order)
    }

    fn into_offsets(self, order: Order) -> Self::IntoOffsets {
        self.layout.into_offsets(order)
    }

    fn fold_ordered_runs<B, F>(&self, order: Order, init: B, f: F) -> B
    where
        F: FnMut(B, isize, usize, isize) -> B,
    {
        self.layout.fold_ordered_runs(order, init, f)
    }

    fn fold_unordered_runs<B, F>(&self, init: B, f: F) -> B
    where
        F: FnMut(B, isize, usize, isize) -> B,
    {
        self.layout.fold_unordered_runs(init, f)
    }
}
