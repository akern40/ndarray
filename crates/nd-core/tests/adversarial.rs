use hegel::{TestCase, generators as gs};
use nd_core::ArrayView;
use nd_iter::NdIter;
use nd_layout::{
    AffineAxis, AffinePlan, AxisStrides, AxisWindows, ConstRank, Extent, InBounds, InBoundsPair,
    InBoundsTiles, IndexAxis, IndexSpace, LaneLayout, Lanes, Layout, Order, Ranked, ShapeN,
    SplitAt, SplitLayouts, StepAxis, TilePlan, Translate, Traverse,
};
use nd_storage::{Cursor, CursorStorage, Storage};

struct Guarded {
    values: Vec<usize>,
}

#[derive(Clone, Copy)]
struct GuardedCursor {
    values: *const usize,
    len: usize,
    position: usize,
}

impl Storage for Guarded {
    type Elem = usize;

    fn displace(&self, position: usize, offset: isize) -> Option<usize> {
        position
            .checked_add_signed(offset)
            .filter(|&position| position <= self.values.len())
    }
}

unsafe impl CursorStorage for Guarded {
    type Cursor = GuardedCursor;

    fn cursor_len(&self) -> usize {
        self.values.len()
    }

    unsafe fn cursor_at(&self, pos: usize) -> GuardedCursor {
        GuardedCursor {
            values: self.values.as_ptr(),
            len: self.values.len(),
            position: pos,
        }
    }
}

impl Cursor for GuardedCursor {
    type Elem = usize;
    type Item<'a> = usize;

    unsafe fn advance(&mut self, stride: isize) {
        let Some(position) = self.position.checked_add_signed(stride) else {
            unreachable!()
        };
        assert!(position <= self.len);
        self.position = position;
    }

    unsafe fn read<'a>(&self) -> usize
    where
        Self: 'a,
    {
        assert!(self.position < self.len);
        let value = unsafe { self.values.add(self.position) };
        unsafe { *value }
    }
}

#[derive(Clone, Copy, Debug)]
struct Lie {
    child: LaneLayout,
    translation: isize,
    plan: (isize, AffineAxis),
    stride: isize,
}

#[derive(Clone, Copy, Debug)]
struct Liar {
    honest: LaneLayout,
    lie: Lie,
}

impl Liar {
    const fn child(self) -> Self {
        Self {
            honest: self.lie.child,
            ..self
        }
    }

    fn place<P: Translate>(this: InBounds<P, Self>) -> Option<InBounds<P, Self>> {
        this.try_map(|liar| Some((liar.child(), liar.lie.translation)))
    }

    fn tiles<P: Translate>(this: &InBounds<P, Self>) -> Option<InBoundsTiles<P, Self, Self>> {
        this.try_derive(|&liar| {
            Some((
                TilePlan::new(liar.child(), liar.child()),
                liar.lie.translation,
            ))
        })
    }
}

impl Ranked for Liar {
    type NDim = ConstRank<1>;

    fn ndim(&self) -> usize {
        1
    }
}

impl IndexSpace for Liar {
    type Shape = ShapeN<1>;
    type Index = [usize; 1];

    fn shape(&self) -> &ShapeN<1> {
        self.honest.shape()
    }

    fn contains(&self, index: &[usize; 1]) -> bool {
        self.honest.contains(index)
    }
}

unsafe impl Layout for Liar {
    fn offset(&self, index: &[usize; 1]) -> Option<isize> {
        self.honest.offset(index)
    }

    fn offset_unchecked(&self, index: &[usize; 1]) -> isize {
        self.honest.offset_unchecked(index)
    }

    fn extent(&self) -> Option<Extent> {
        self.honest.extent()
    }

    fn is_unique(&self) -> bool {
        self.honest.is_unique()
    }
}

impl AxisStrides for Liar {
    fn axis_stride(&self, _axis: usize) -> Option<isize> {
        Some(self.lie.stride)
    }
}

impl Traverse for Liar {
    fn unordered_plan(&self) -> Option<AffinePlan<ConstRank<1>>> {
        let (base, axis) = self.lie.plan;
        AffinePlan::try_from_axes(base, &[axis])
    }

    fn ordered_plan(&self, _order: Order) -> Option<AffinePlan<ConstRank<1>>> {
        self.unordered_plan()
    }
}

impl SplitAt for Liar {
    type Part = Self;

    fn split_at<P: Translate>(
        this: InBounds<P, Self>,
        _axis: usize,
        _index: usize,
    ) -> Option<InBoundsPair<P, Self, Self>> {
        this.try_split(|liar| Some(SplitLayouts::new(liar, liar.child(), liar.lie.translation)))
    }
}

impl StepAxis for Liar {
    type Stepped = Self;

    fn step_axis<P: Translate>(
        this: InBounds<P, Self>,
        _axis: usize,
        _step: isize,
    ) -> Option<InBounds<P, Self>> {
        Self::place(this)
    }
}

impl IndexAxis for Liar {
    type Indexed = Self;

    fn index_axis<P: Translate>(
        this: InBounds<P, Self>,
        _axis: usize,
        _index: usize,
    ) -> Option<InBounds<P, Self>> {
        Self::place(this)
    }
}

impl Lanes for Liar {
    type Outer = Self;
    type Lane = Self;

    fn lanes_plan<P: Translate>(
        this: &InBounds<P, Self>,
        _axis: usize,
    ) -> Option<InBoundsTiles<P, Self, Self>> {
        Self::tiles(this)
    }
}

impl AxisWindows for Liar {
    type Outer = Self;
    type Window = Self;

    fn axis_windows_plan<P: Translate>(
        this: &InBounds<P, Self>,
        _axis: usize,
        _window_size: usize,
    ) -> Option<InBoundsTiles<P, Self, Self>> {
        Self::tiles(this)
    }
}

#[hegel::composite]
fn lanes(tc: &TestCase) -> LaneLayout {
    let len = tc.draw(gs::integers::<usize>().max_value(5));
    let stride = tc.draw(gs::integers::<isize>().min_value(-4).max_value(4));
    let Some(lane) = LaneLayout::try_new(len, stride) else {
        unreachable!()
    };
    lane
}

#[hegel::composite]
fn liars(tc: &TestCase) -> Liar {
    let small = || gs::integers::<isize>().min_value(-6).max_value(6);
    Liar {
        honest: tc.draw(lanes()),
        lie: Lie {
            child: tc.draw(lanes()),
            translation: tc.draw(small()),
            plan: (
                tc.draw(small()),
                AffineAxis::new(
                    tc.draw(gs::integers::<usize>().max_value(6)),
                    tc.draw(small()),
                ),
            ),
            stride: tc.draw(small()),
        },
    }
}

fn tight(liar: &Liar) -> (Guarded, usize) {
    let extent = liar.extent().unwrap_or(Extent::ORIGIN);
    let zero = extent.min.unsigned_abs();
    let values = (0..=zero + extent.max.unsigned_abs()).collect();
    (Guarded { values }, zero)
}

fn read_everything(view: ArrayView<'_, GuardedCursor, Liar>) {
    let _ = view.iter_unord().fold(0, usize::wrapping_add);
    for order in [Order::RowMajor, Order::ColMajor] {
        let _ = view.iter_ord(order).fold(0, usize::wrapping_add);
        for value in view.iter_ord(order) {
            core::hint::black_box(value);
        }
    }
    for index in 0..view.shape().as_array()[0] {
        assert!(view.get(&[index]).is_some());
    }
}

fn read_plans(liar: Liar) {
    let (storage, zero) = tight(&liar);
    let Some(view) = ArrayView::try_new(&storage, liar, zero) else {
        unreachable!()
    };
    read_everything(view);
}

fn read_transformations(liar: Liar) {
    let (storage, zero) = tight(&liar);
    let Some(view) = ArrayView::try_new(&storage, liar, zero) else {
        unreachable!()
    };

    if let Some((left, right)) = view.try_split_at(0, 0) {
        read_everything(left);
        read_everything(right);
    }
    for child in view.axis(0).iter() {
        read_everything(child);
    }
}

fn read_tiles(liar: Liar) {
    let (storage, zero) = tight(&liar);
    let Some(view) = ArrayView::try_new(&storage, liar, zero) else {
        unreachable!()
    };

    let lanes = || view.axis(0).try_lanes();
    let tilings = [
        lanes(),
        view.axis(0).try_windows(1),
        lanes().and_then(|tiles| tiles.try_step_axis(0, 1)),
        lanes().and_then(|tiles| Some(tiles.try_split_at(0, 0)?.1)),
    ];
    for tiles in tilings.into_iter().flatten() {
        for tile in tiles.into_iter_in(Order::RowMajor) {
            read_everything(tile);
        }
    }
}

#[hegel::test]
fn lying_plans_never_read_outside_storage(tc: TestCase) {
    read_plans(tc.draw(liars()));
}

#[hegel::test]
fn lying_transformations_never_read_outside_storage(tc: TestCase) {
    read_transformations(tc.draw(liars()));
}

#[hegel::test]
fn lying_tile_plans_never_read_outside_storage(tc: TestCase) {
    read_tiles(tc.draw(liars()));
}

#[test]
fn small_lies_never_read_outside_storage() {
    let lane = |len, stride| LaneLayout::try_new(len, stride).unwrap();
    for honest in [lane(0, 1), lane(3, 2), lane(3, -1)] {
        for child in [lane(0, 3), lane(1, 1), lane(2, 1), lane(3, -2)] {
            for translation in [-3, 0, 1, 4] {
                for plan in [
                    (0, AffineAxis::new(3, 2)),
                    (1, AffineAxis::new(3, 2)),
                    (-2, AffineAxis::new(3, 1)),
                ] {
                    let lie = Lie {
                        child,
                        translation,
                        plan,
                        stride: translation,
                    };
                    let liar = Liar { honest, lie };
                    read_plans(liar);
                    read_transformations(liar);
                    read_tiles(liar);
                }
            }
        }
    }
}
