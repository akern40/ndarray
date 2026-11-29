use core::fmt;

use nd_core::{ArrayBase, PositionalTraversal, RefTraversal};
use nd_layout::{AxisOps, ConstRank, IndexSpace, Layout, LogicalOffsets, Ranked, Shape, ShapeN};
use nd_slice_storage::SliceStorage;
use nd_strided_layout::StridedLayout;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Cov3x3xN {
    n: usize,
}

impl Cov3x3xN {
    fn try_new(n: usize) -> Option<Self> {
        let elements = n.checked_mul(9)?;
        if elements != 0 {
            isize::try_from(elements.checked_sub(1)?).ok()?;
        }
        Some(Self { n })
    }

    fn batch_len(self) -> usize {
        self.n
    }

    fn as_strided(self) -> StridedLayout<3> {
        match StridedLayout::try_new(ShapeN::new([3, 3, self.n]), [3, 1, 9]) {
            Some(layout) => layout,
            None => unreachable!(),
        }
    }
}

impl Ranked for Cov3x3xN {
    type NDim = ConstRank<3>;

    fn ndim(&self) -> usize {
        3
    }
}

impl Shape for Cov3x3xN {
    type Iter<'a>
        = core::array::IntoIter<usize, 3>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize> {
        match axis {
            0 | 1 => Some(3),
            2 => Some(self.n),
            _ => None,
        }
    }

    fn iter(&self) -> Self::Iter<'_> {
        [3, 3, self.n].into_iter()
    }
}

#[derive(Debug, Clone)]
struct Cov3x3xNIndices {
    n: usize,
    next: Option<[usize; 3]>,
}

impl Cov3x3xNIndices {
    fn new(n: usize) -> Self {
        Self {
            n,
            next: (n > 0).then_some([0, 0, 0]),
        }
    }
}

impl Iterator for Cov3x3xNIndices {
    type Item = [usize; 3];

    fn next(&mut self) -> Option<Self::Item> {
        let current = self.next?;
        let [row, column, batch] = current;
        self.next = if batch + 1 < self.n {
            Some([row, column, batch + 1])
        } else if column + 1 < 3 {
            Some([row, column + 1, 0])
        } else if row + 1 < 3 {
            Some([row + 1, 0, 0])
        } else {
            None
        };
        Some(current)
    }
}

impl IndexSpace for Cov3x3xN {
    type Shape = Self;
    type Index = [usize; 3];
    type Indices<'a>
        = Cov3x3xNIndices
    where
        Self: 'a;

    fn shape(&self) -> &Self::Shape {
        self
    }

    fn contains(&self, index: &Self::Index) -> bool {
        index[0] < 3 && index[1] < 3 && index[2] < self.n
    }

    fn indices(&self) -> Self::Indices<'_> {
        Cov3x3xNIndices::new(self.n)
    }
}

impl Layout for Cov3x3xN {
    type Offsets<'a>
        = LogicalOffsets<'a, Self>
    where
        Self: 'a;

    fn offset(&self, index: &Self::Index) -> Option<isize> {
        if !self.contains(index) {
            return None;
        }
        let offset = index[0]
            .checked_mul(3)?
            .checked_add(index[1])?
            .checked_add(index[2].checked_mul(9)?)?;
        isize::try_from(offset).ok()
    }

    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        (index[0] * 3 + index[1] + index[2] * 9).cast_signed()
    }

    fn offset_bounds(&self) -> Option<(isize, isize)> {
        if self.n == 0 {
            return None;
        }
        let max = self.n.checked_mul(9)?.checked_sub(1)?;
        isize::try_from(max).ok().map(|max| (0, max))
    }

    fn is_unique(&self) -> bool {
        true
    }

    fn forward_contiguous_len(&self) -> Option<usize> {
        match self.n {
            0 => Some(0),
            1 => Some(9),
            _ => None,
        }
    }

    fn offsets(&self) -> Self::Offsets<'_> {
        LogicalOffsets::new(self)
    }
}

impl AxisOps for Cov3x3xN {
    type Reversed = StridedLayout<3>;
    type Inverted = StridedLayout<3>;

    fn reverse_axes(self) -> Self::Reversed {
        self.as_strided().reverse_axes()
    }

    fn invert_axis(self, axis: usize) -> Option<(Self::Inverted, isize)> {
        self.as_strided().invert_axis(axis)
    }
}

struct CovSliceTraversal;

struct CovSliceIter<'a, 'data, T> {
    inner: CovSliceIterInner<'a, 'data, T>,
}

enum CovSliceIterInner<'a, 'data, T>
where
    'data: 'a,
{
    Contiguous(core::slice::Iter<'data, T>),
    Positional(<PositionalTraversal as RefTraversal<SliceStorage<'data, T>, Cov3x3xN>>::Iter<'a>),
}

impl<'data, T> RefTraversal<SliceStorage<'data, T>, Cov3x3xN> for CovSliceTraversal {
    type Iter<'a>
        = CovSliceIter<'a, 'data, T>
    where
        SliceStorage<'data, T>: 'a,
        Cov3x3xN: 'a,
        Self: 'a;

    fn iter<'a>(
        self,
        storage: &'a SliceStorage<'data, T>,
        layout: &'a Cov3x3xN,
        zero_position: &'a usize,
    ) -> Self::Iter<'a>
    where
        Self: 'a,
    {
        let len = layout.batch_len() * 9;
        if let Some(slice) = storage.slice(*zero_position, len) {
            return CovSliceIter {
                inner: CovSliceIterInner::Contiguous(slice.iter()),
            };
        }
        CovSliceIter {
            inner: CovSliceIterInner::Positional(RefTraversal::iter(
                PositionalTraversal,
                storage,
                layout,
                zero_position,
            )),
        }
    }
}

impl<T> fmt::Debug for CovSliceIter<'_, '_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CovSliceIter").finish_non_exhaustive()
    }
}

impl<'a, 'data, T> Iterator for CovSliceIter<'a, 'data, T>
where
    'data: 'a,
{
    type Item = &'data T;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            CovSliceIterInner::Contiguous(iter) => iter.next(),
            CovSliceIterInner::Positional(iter) => iter.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.inner {
            CovSliceIterInner::Contiguous(iter) => iter.size_hint(),
            CovSliceIterInner::Positional(iter) => iter.size_hint(),
        }
    }

    fn fold<Acc, G>(self, init: Acc, f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        match self.inner {
            CovSliceIterInner::Contiguous(iter) => iter.fold(init, f),
            CovSliceIterInner::Positional(iter) => iter.fold(init, f),
        }
    }
}

fn sorted(values: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut values = values.into_iter().collect::<Vec<_>>();
    values.sort_unstable();
    values
}

#[test]
fn covariance_shape_exposes_static_and_dynamic_axis_lengths() {
    let Some(layout) = Cov3x3xN::try_new(2) else {
        unreachable!()
    };

    assert_eq!(layout.ndim(), 3);
    assert_eq!(layout.axis_len(0), Some(3));
    assert_eq!(layout.axis_len(1), Some(3));
    assert_eq!(layout.axis_len(2), Some(2));
    assert_eq!(layout.axis_len(3), None);
    assert_eq!(layout.iter().collect::<Vec<_>>(), [3, 3, 2]);
    assert_eq!(layout.shape().size(), Some(18));
    assert_eq!(layout.batch_len(), 2);
}

#[test]
fn covariance_offsets_are_matrix_major() {
    let Some(layout) = Cov3x3xN::try_new(2) else {
        unreachable!()
    };

    assert_eq!(layout.offset(&[0, 0, 0]), Some(0));
    assert_eq!(layout.offset(&[2, 2, 0]), Some(8));
    assert_eq!(layout.offset(&[0, 0, 1]), Some(9));
    assert_eq!(layout.offset(&[2, 2, 1]), Some(17));
    assert_eq!(layout.offset(&[3, 0, 0]), None);
    assert_eq!(layout.offset_bounds(), Some((0, 17)));
    assert!(layout.is_unique());
    assert_eq!(layout.forward_contiguous_len(), None);
}

#[test]
fn covariance_indices_cover_the_logical_space() {
    let Some(layout) = Cov3x3xN::try_new(2) else {
        unreachable!()
    };

    let indices = layout.indices().collect::<Vec<_>>();
    assert_eq!(indices.len(), 18);
    assert_eq!(indices[0], [0, 0, 0]);
    assert_eq!(indices[1], [0, 0, 1]);
    assert_eq!(indices[2], [0, 1, 0]);
    assert_eq!(indices[17], [2, 2, 1]);
    assert!(indices.iter().all(|index| layout.contains(index)));
}

#[test]
fn covariance_layout_composes_and_iterates_without_special_casing() {
    let data = (0..18).collect::<Vec<_>>();
    let Some(layout) = Cov3x3xN::try_new(2) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(SliceStorage::new(&data), layout, 0) else {
        unreachable!()
    };

    assert_eq!(array.get(&[0, 0, 0]), Some(&0));
    assert_eq!(array.get(&[2, 2, 0]), Some(&8));
    assert_eq!(array.get(&[0, 0, 1]), Some(&9));
    assert_eq!(array.get(&[2, 2, 1]), Some(&17));
    assert_eq!(sorted(array.iter().copied()), data);
}

#[test]
fn covariance_traversal_plan_uses_memory_order_contiguity() {
    let data = (0..18).collect::<Vec<_>>();
    let Some(layout) = Cov3x3xN::try_new(2) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(SliceStorage::new(&data), layout, 0) else {
        unreachable!()
    };

    let values = array
        .iter_with(CovSliceTraversal)
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(values, data);
}

#[test]
fn covariance_layout_runtime_axis_operations_erase_static_knowledge() {
    let Some(layout) = Cov3x3xN::try_new(2) else {
        unreachable!()
    };

    let reversed: StridedLayout<3> = layout.reverse_axes();
    assert_eq!(reversed.shape().as_array(), &[2, 3, 3]);
    assert_eq!(reversed.strides(), &[9, 1, 3]);

    let inverted = layout.invert_axis(2);
    assert!(inverted.is_some());
    if let Some((inverted, translation)) = inverted {
        let inverted: StridedLayout<3> = inverted;
        assert_eq!(translation, 9);
        assert_eq!(inverted.shape().as_array(), &[3, 3, 2]);
        assert_eq!(inverted.strides(), &[3, 1, -9]);
    }
}

#[test]
fn empty_covariance_layout_has_no_offset_bounds() {
    let Some(layout) = Cov3x3xN::try_new(0) else {
        unreachable!()
    };
    let data: [usize; 0] = [];
    let array = ArrayBase::try_compose(SliceStorage::new(&data), layout, 0);

    assert_eq!(layout.offset_bounds(), None);
    assert_eq!(layout.forward_contiguous_len(), Some(0));
    assert!(array.is_some());
    if let Some(array) = array {
        assert_eq!(array.iter().count(), 0);
    }
}
