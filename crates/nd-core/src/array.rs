use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;
use core::mem::size_of;
use core::ops::{Deref, DerefMut};
use core::ptr;

use nd_layout::{
    ExactChunks, Extent, InBounds, IndexSpace, Indices, IterInOrder, Layout, Order, Ranked, Shape,
    SplitAt, Traverse, Windows,
};
use nd_storage::{Cursor, CursorMut, CursorStorage, CursorStorageMut, PtrCursor, StableStorage};

use crate::placed::{CursorBounds, Exclusive, Placed, Shared};
use crate::traversal::collect_mapped_array;
use crate::{
    ArrayUnordIter, ArrayUnordIterMut, AxisView, AxisViewMut, FromArray, Indexed, OffsetIter,
    OffsetIterMut, Tiles, TilesMut, WindowsMut,
};

pub type Pair<T> = (T, T);

#[derive(Clone, Copy)]
struct ArrayParts<C: Cursor, L: Layout, Tail: ?Sized> {
    placed: CursorBounds<C, L>,
    _dst: Tail,
}

type ArrayPartsSized<C, L> = ArrayParts<C, L, [(); 0]>;
type ArrayPartsUnsized<C, L> = ArrayParts<C, L, [()]>;

impl<C: Cursor, L: Layout, Tail: ?Sized> ArrayParts<C, L, Tail> {
    #[inline]
    const fn cursor(&self) -> C {
        self.placed.origin().cursor()
    }

    #[inline]
    const fn layout(&self) -> &L {
        self.placed.inner()
    }
}

impl<C: Cursor, L: Layout> ArrayPartsSized<C, L> {
    #[inline]
    const unsafe fn new(cursor: C, layout: L) -> Self {
        Self::from_placed(unsafe { InBounds::new_unchecked(Placed::new(cursor), layout) })
    }

    fn try_root<S>(storage: &S, layout: L, zero_position: usize) -> Option<Self>
    where
        S: CursorStorage<Cursor = C>,
    {
        validate_cursor_storage_layout(storage, &layout, zero_position)?;
        let cursor = unsafe { storage.cursor_at(zero_position) };
        Some(unsafe { Self::new(cursor, layout) })
    }

    fn try_root_mut<S>(storage: &mut S, layout: L, zero_position: usize) -> Option<Self>
    where
        S: CursorStorageMut<Cursor = C>,
        C: CursorMut,
    {
        if !layout.is_unique() {
            return None;
        }
        validate_cursor_storage_layout(storage, &layout, zero_position)?;
        let cursor = unsafe { storage.cursor_at_mut(zero_position) };
        Some(unsafe { Self::new(cursor, layout) })
    }

    #[inline]
    const fn from_placed(placed: CursorBounds<C, L>) -> Self {
        Self { placed, _dst: [] }
    }

    #[inline]
    fn into_cursor_and_layout(self) -> (C, L) {
        let (origin, layout) = self.placed.into_parts();
        (origin.cursor(), layout)
    }

    #[inline]
    const fn as_array_ref(&self) -> &ArrayRef<C, L> {
        let unsized_ref: &ArrayPartsUnsized<C, L> = self;
        let ptr = ptr::from_ref(unsized_ref) as *const ArrayRef<C, L>;
        unsafe { &*ptr }
    }

    #[inline]
    const fn as_array_ref_mut(&mut self) -> &mut ArrayRef<C, L> {
        let unsized_ref: &mut ArrayPartsUnsized<C, L> = self;
        let ptr = ptr::from_mut(unsized_ref) as *mut ArrayRef<C, L>;
        unsafe { &mut *ptr }
    }
}

impl<C: Cursor + fmt::Debug, L: Layout + fmt::Debug> fmt::Debug for ArrayPartsSized<C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayParts")
            .field("cursor", &self.cursor())
            .field("layout", &self.layout())
            .finish()
    }
}

#[derive(Clone, Copy)]
pub struct RawArrayParts<C: Cursor, L: Layout>(ArrayPartsSized<C, L>);

impl<C: Cursor, L: Layout> RawArrayParts<C, L> {
    #[inline]
    pub const unsafe fn new(cursor: C, layout: L) -> Self {
        Self(unsafe { ArrayPartsSized::new(cursor, layout) })
    }

    pub unsafe fn from_storage<S>(storage: &S, layout: L, zero_position: usize) -> Option<Self>
    where
        S: CursorStorage<Cursor = C>,
    {
        ArrayPartsSized::try_root(storage, layout, zero_position).map(Self)
    }

    pub unsafe fn move_to_storage<S>(&mut self, storage: &S, zero_position: usize) -> Option<()>
    where
        S: CursorStorage<Cursor = C>,
    {
        validate_cursor_storage_layout(storage, self.layout(), zero_position)?;
        let cursor = unsafe { storage.cursor_at(zero_position) };
        unsafe { self.0.placed.set_origin(Placed::new(cursor)) };
        Some(())
    }

    #[inline]
    pub const fn cursor(&self) -> C {
        self.0.cursor()
    }

    #[inline]
    pub const fn layout(&self) -> &L {
        self.0.layout()
    }

    #[inline]
    pub unsafe fn set_parts(&mut self, cursor: C, layout: L) {
        self.0.placed = unsafe { InBounds::new_unchecked(Placed::new(cursor), layout) };
    }

    #[inline]
    pub const fn as_array_ref(&self) -> &ArrayRef<C, L> {
        self.0.as_array_ref()
    }

    #[inline]
    pub const unsafe fn as_array_ref_mut(&mut self) -> &mut ArrayRef<C, L> {
        self.0.as_array_ref_mut()
    }

    #[inline]
    pub fn into_parts(self) -> (C, L) {
        self.0.into_cursor_and_layout()
    }
}

impl<C: Cursor + fmt::Debug, L: Layout + fmt::Debug> fmt::Debug for RawArrayParts<C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawArrayParts")
            .field("cursor", &self.0.cursor())
            .field("layout", &self.0.layout())
            .finish()
    }
}

#[repr(transparent)]
pub struct ArrayRef<C: Cursor, L: Layout>(ArrayPartsUnsized<C, L>);

unsafe impl<C: Cursor, L: Layout> Send for ArrayRef<C, L>
where
    C::Elem: Send,
    L: Send,
{
}

unsafe impl<C: Cursor, L: Layout> Sync for ArrayRef<C, L>
where
    C::Elem: Sync,
    L: Sync,
{
}

impl<C: Cursor + fmt::Debug, L: Layout + fmt::Debug> fmt::Debug for ArrayRef<C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayRef")
            .field("cursor", &self.0.cursor())
            .field("layout", &self.0.layout())
            .finish()
    }
}

impl<C: Cursor, L: Layout> ArrayRef<C, L> {
    #[inline]
    pub const fn layout(&self) -> &L {
        self.0.layout()
    }

    #[inline]
    pub const fn cursor(&self) -> C {
        self.0.cursor()
    }

    #[inline]
    pub fn view(&self) -> ArrayView<'_, C, L>
    where
        L: Clone,
    {
        ArrayView {
            parts: unsafe { ArrayPartsSized::new(self.0.cursor(), self.0.layout().clone()) },
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn get(&self, index: &L::Index) -> Option<C::Item<'_>> {
        let offset = self.0.layout().offset(index)?;
        let mut cursor = self.0.cursor();
        unsafe { cursor.advance(offset) };
        Some(unsafe { cursor.read() })
    }

    #[inline]
    pub fn iter_ord(&self, order: Order) -> OffsetIter<'_, C, L>
    where
        L: Traverse,
    {
        OffsetIter::new(self, order)
    }

    #[inline]
    pub fn indexed_iter(&self, order: Order) -> Indexed<OffsetIter<'_, C, L>, L::Shape>
    where
        L::Shape: Clone,
        Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
        L: Traverse,
    {
        let indices = Indices::from(self.0.layout().shape().clone()).iter_in(order);
        Indexed::new(self.iter_ord(order), indices)
    }

    #[inline]
    pub fn iter_unord(&self) -> ArrayUnordIter<'_, C, L>
    where
        L: Clone,
    {
        ArrayUnordIter::new(self.view())
    }

    pub fn collect_ord<'a, Out>(&'a self, order: Order) -> Out
    where
        C::Elem: Clone,
        C::Item<'a>: Borrow<C::Elem>,
        Out: FromArray<C::Elem>,
        L: Traverse,
    {
        collect_mapped_array(self, |item| item.borrow().clone(), Some(order))
    }

    pub fn collect_unord<'a, Out>(&'a self) -> Out
    where
        C::Elem: Clone,
        C::Item<'a>: Borrow<C::Elem>,
        Out: FromArray<C::Elem>,
        L: Traverse,
    {
        collect_mapped_array(self, |item| item.borrow().clone(), None)
    }
}

impl<C: Cursor, L: Layout> ArrayRef<C, L> {
    #[inline]
    pub(crate) fn shared_plan<U, F>(&self, plan: F) -> Option<Shared<'_, C, U>>
    where
        F: FnOnce(&CursorBounds<C, L>) -> Option<CursorBounds<C, U>>,
    {
        let placed = plan(&self.0.placed)?;
        Some(unsafe { Shared::new(placed) })
    }
}

impl<C: CursorMut, L: Layout> ArrayRef<C, L> {
    #[inline]
    pub(crate) fn exclusive_plan<U, F>(&mut self, plan: F) -> Option<Exclusive<'_, C, U>>
    where
        F: FnOnce(&CursorBounds<C, L>) -> Option<CursorBounds<C, U>>,
    {
        let placed = plan(&self.0.placed)?;
        Some(unsafe { Exclusive::new(placed) })
    }

    #[inline]
    pub(crate) const fn exclusive_layout(&mut self) -> Exclusive<'_, C, &L> {
        let array: &Self = self;
        unsafe { Exclusive::new(array.0.placed.as_ref()) }
    }

    #[inline]
    pub fn view_mut(&mut self) -> ArrayViewMut<'_, C, L>
    where
        L: Clone,
    {
        ArrayViewMut {
            parts: unsafe { ArrayPartsSized::new(self.0.cursor(), self.0.layout().clone()) },
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn get_mut(&mut self, index: &L::Index) -> Option<C::ItemMut<'_>> {
        let offset = self.0.layout().offset(index)?;
        let mut cursor = self.0.cursor();
        unsafe { cursor.advance(offset) };
        Some(unsafe { cursor.read_mut() })
    }

    #[inline]
    pub fn iter_ord_mut(&mut self, order: Order) -> OffsetIterMut<'_, C, L>
    where
        L: Traverse,
    {
        OffsetIterMut::new(self, order)
    }

    #[inline]
    pub fn iter_unord_mut(&mut self) -> ArrayUnordIterMut<'_, C, L>
    where
        L: Clone,
    {
        ArrayUnordIterMut::new(self.view_mut())
    }

    #[inline]
    pub fn indexed_iter_mut(&mut self, order: Order) -> Indexed<OffsetIterMut<'_, C, L>, L::Shape>
    where
        L::Shape: Clone,
        Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
        L: Traverse,
    {
        let indices = Indices::from(self.0.layout().shape().clone()).iter_in(order);
        Indexed::new(self.iter_ord_mut(order), indices)
    }

    #[inline]
    pub fn try_axis_mut(&mut self, axis: usize) -> Option<AxisViewMut<'_, C, L>> {
        AxisViewMut::new(self, axis)
    }

    #[inline]
    #[track_caller]
    pub fn axis_mut(&mut self, axis: usize) -> AxisViewMut<'_, C, L> {
        let ndim = self.0.layout().shape().ndim();
        let Some(view) = self.try_axis_mut(axis) else {
            panic_axis_out_of_bounds(axis, ndim);
        };
        view
    }
}

impl<C: Cursor, L: Layout> ArrayRef<C, L> {
    #[inline]
    pub fn try_axis(&self, axis: usize) -> Option<AxisView<'_, C, L>> {
        AxisView::new(self, axis)
    }

    #[inline]
    #[track_caller]
    pub fn axis(&self, axis: usize) -> AxisView<'_, C, L> {
        let Some(view) = self.try_axis(axis) else {
            panic_axis_out_of_bounds(axis, self.0.layout().shape().ndim());
        };
        view
    }
}

impl<C: Cursor, L: ExactChunks> ArrayRef<C, L> {
    #[inline]
    pub fn try_exact_chunks(
        &self,
        chunk_shape: &L::Shape,
    ) -> Option<Tiles<'_, C, L::Outer, L::Chunk>> {
        let plan = self.shared_plan(|array| array.exact_chunks_plan(chunk_shape))?;
        Some(Tiles::new(plan))
    }

    #[inline]
    #[track_caller]
    pub fn exact_chunks(&self, chunk_shape: &L::Shape) -> Tiles<'_, C, L::Outer, L::Chunk> {
        let Some(tiles) = self.try_exact_chunks(chunk_shape) else {
            panic_invalid_tile_shape("exact_chunks", chunk_shape, self.0.layout().shape());
        };
        tiles
    }
}

impl<C: CursorMut, L: ExactChunks> ArrayRef<C, L> {
    #[inline]
    pub fn try_exact_chunks_mut(
        &mut self,
        chunk_shape: &L::Shape,
    ) -> Option<TilesMut<'_, C, L::Outer, L::Chunk>> {
        let plan = self.exclusive_plan(|array| array.exact_chunks_plan(chunk_shape))?;
        Some(TilesMut::new(plan))
    }

    #[inline]
    #[track_caller]
    pub fn exact_chunks_mut(
        &mut self,
        chunk_shape: &L::Shape,
    ) -> TilesMut<'_, C, L::Outer, L::Chunk> {
        let plan = self.exclusive_plan(|array| {
            let plan = array.exact_chunks_plan(chunk_shape);
            if plan.is_none() {
                panic_invalid_tile_shape("exact_chunks_mut", chunk_shape, array.inner().shape());
            }
            plan
        });
        let Some(plan) = plan else { unreachable!() };
        TilesMut::new(plan)
    }
}

impl<C: Cursor, L: Windows> ArrayRef<C, L> {
    #[inline]
    pub fn try_windows(
        &self,
        window_shape: &L::Shape,
    ) -> Option<Tiles<'_, C, L::Outer, L::Window>> {
        let plan = self.shared_plan(|array| array.windows_plan(window_shape))?;
        Some(Tiles::new(plan))
    }

    #[inline]
    #[track_caller]
    pub fn windows(&self, window_shape: &L::Shape) -> Tiles<'_, C, L::Outer, L::Window> {
        let Some(tiles) = self.try_windows(window_shape) else {
            panic_invalid_tile_shape("windows", window_shape, self.0.layout().shape());
        };
        tiles
    }
}

impl<C: CursorMut, L: Windows> ArrayRef<C, L> {
    #[inline]
    pub fn try_windows_mut(
        &mut self,
        window_shape: &L::Shape,
    ) -> Option<WindowsMut<'_, C, L::Outer, L::Window>> {
        let plan = self.exclusive_plan(|array| array.windows_plan(window_shape))?;
        Some(WindowsMut::new(plan, Order::RowMajor))
    }

    #[inline]
    #[track_caller]
    pub fn windows_mut(
        &mut self,
        window_shape: &L::Shape,
    ) -> WindowsMut<'_, C, L::Outer, L::Window> {
        let plan = self.exclusive_plan(|array| {
            let plan = array.windows_plan(window_shape);
            if plan.is_none() {
                panic_invalid_tile_shape("windows_mut", window_shape, array.inner().shape());
            }
            plan
        });
        let Some(plan) = plan else { unreachable!() };
        WindowsMut::new(plan, Order::RowMajor)
    }
}

impl<C: Cursor, L: Layout> Ranked for ArrayRef<C, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.0.layout().ndim()
    }
}

impl<C: Cursor, L: Layout> IndexSpace for ArrayRef<C, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.0.layout().shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.0.layout().contains(index)
    }
}

#[derive(Clone, Copy)]
pub struct ArrayView<'a, C: Cursor, L: Layout> {
    parts: ArrayPartsSized<C, L>,
    _marker: PhantomData<&'a ()>,
}

unsafe impl<C: Cursor, L: Layout> Send for ArrayView<'_, C, L>
where
    C::Elem: Sync,
    L: Send,
{
}

unsafe impl<C: Cursor, L: Layout> Sync for ArrayView<'_, C, L>
where
    C::Elem: Sync,
    L: Sync,
{
}

impl<C: Cursor + fmt::Debug, L: Layout + fmt::Debug> fmt::Debug for ArrayView<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayView")
            .field("cursor", &self.parts.cursor())
            .field("layout", &self.parts.layout())
            .finish()
    }
}

impl<'a, C: Cursor, L: Layout> ArrayView<'a, C, L> {
    pub fn try_new<S>(storage: &'a S, layout: L, zero_position: usize) -> Option<Self>
    where
        S: CursorStorage<Cursor = C>,
    {
        Some(Self {
            parts: ArrayPartsSized::try_root(storage, layout, zero_position)?,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub const unsafe fn from_raw_parts(cursor: C, layout: L) -> Self {
        Self {
            parts: unsafe { ArrayPartsSized::new(cursor, layout) },
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn into_parts(self) -> (C, L) {
        self.parts.into_cursor_and_layout()
    }
}

impl<'a, C: Cursor, L: SplitAt> ArrayView<'a, C, L> {
    #[inline]
    pub fn try_split_at(
        self,
        axis: usize,
        index: usize,
    ) -> Option<Pair<ArrayView<'a, C, L::Part>>> {
        let placed = self.parts.placed;
        let handle = unsafe { Shared::new(placed) };
        let (left, right) = handle.split(|layout| layout.split_at(axis, index))?;
        Some((left.into(), right.into()))
    }
}

impl<'a, C: Cursor, L: Layout> From<Shared<'a, C, L>> for ArrayView<'a, C, L> {
    #[inline]
    fn from(shared: Shared<'a, C, L>) -> Self {
        Self {
            parts: ArrayPartsSized::from_placed(shared.into_placed()),
            _marker: PhantomData,
        }
    }
}

impl<'a, T, L: Layout> ArrayView<'a, PtrCursor<T>, L> {
    pub fn try_from_slice(slice: &'a [T], layout: L, zero_position: usize) -> Option<Self> {
        Some(Self {
            parts: ArrayPartsSized::try_root(&slice, layout, zero_position)?,
            _marker: PhantomData,
        })
    }
}

impl<C: Cursor, L: Layout> Deref for ArrayView<'_, C, L> {
    type Target = ArrayRef<C, L>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.parts.as_array_ref()
    }
}

impl<C: Cursor, L: Layout> Ranked for ArrayView<'_, C, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.parts.layout().ndim()
    }
}

impl<C: Cursor, L: Layout> IndexSpace for ArrayView<'_, C, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.parts.layout().shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.parts.layout().contains(index)
    }
}

pub struct ArrayViewMut<'a, C: CursorMut, L: Layout> {
    parts: ArrayPartsSized<C, L>,
    _marker: PhantomData<&'a mut C>,
}

unsafe impl<C: CursorMut, L: Layout> Send for ArrayViewMut<'_, C, L>
where
    C::Elem: Send,
    L: Send,
{
}

unsafe impl<C: CursorMut, L: Layout> Sync for ArrayViewMut<'_, C, L>
where
    C::Elem: Sync,
    L: Sync,
{
}

impl<C: CursorMut + fmt::Debug, L: Layout + fmt::Debug> fmt::Debug for ArrayViewMut<'_, C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayViewMut")
            .field("cursor", &self.parts.cursor())
            .field("layout", &self.parts.layout())
            .finish()
    }
}

impl<'a, C: CursorMut, L: Layout> ArrayViewMut<'a, C, L> {
    pub fn try_new<S>(storage: &'a mut S, layout: L, zero_position: usize) -> Option<Self>
    where
        S: CursorStorageMut<Cursor = C>,
    {
        Some(Self {
            parts: ArrayPartsSized::try_root_mut(storage, layout, zero_position)?,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub const unsafe fn from_raw_parts(cursor: C, layout: L) -> Self {
        Self {
            parts: unsafe { ArrayPartsSized::new(cursor, layout) },
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn into_parts(self) -> (C, L) {
        self.parts.into_cursor_and_layout()
    }
}

impl<'a, C: CursorMut, L: SplitAt> ArrayViewMut<'a, C, L> {
    #[inline]
    pub fn try_split_at(
        self,
        axis: usize,
        index: usize,
    ) -> Option<Pair<ArrayViewMut<'a, C, L::Part>>> {
        let placed = self.parts.placed;
        let handle = unsafe { Exclusive::new(placed) };
        let (left, right) =
            unsafe { handle.split_unchecked(|layout| layout.split_at(axis, index)) }?;
        Some((left.into(), right.into()))
    }
}

impl<'a, C: CursorMut, L: Layout> From<Exclusive<'a, C, L>> for ArrayViewMut<'a, C, L> {
    #[inline]
    fn from(exclusive: Exclusive<'a, C, L>) -> Self {
        Self {
            parts: ArrayPartsSized::from_placed(exclusive.into_placed()),
            _marker: PhantomData,
        }
    }
}

impl<'a, T, L: Layout> ArrayViewMut<'a, PtrCursor<T>, L> {
    pub fn try_from_slice(mut slice: &'a mut [T], layout: L, zero_position: usize) -> Option<Self> {
        Some(Self {
            parts: ArrayPartsSized::try_root_mut(&mut slice, layout, zero_position)?,
            _marker: PhantomData,
        })
    }
}

impl<C: CursorMut, L: Layout> Deref for ArrayViewMut<'_, C, L> {
    type Target = ArrayRef<C, L>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.parts.as_array_ref()
    }
}

impl<C: CursorMut, L: Layout> DerefMut for ArrayViewMut<'_, C, L> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.parts.as_array_ref_mut()
    }
}

impl<C: CursorMut, L: Layout> Ranked for ArrayViewMut<'_, C, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.parts.layout().ndim()
    }
}

impl<C: CursorMut, L: Layout> IndexSpace for ArrayViewMut<'_, C, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.parts.layout().shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.parts.layout().contains(index)
    }
}

pub struct Array<O: StableStorage, L: Layout> {
    parts: ArrayPartsSized<O::Cursor, L>,
    owner: O,
}

unsafe impl<O: StableStorage, L: Layout> Send for Array<O, L>
where
    O: Send,
    L: Send,
{
}

unsafe impl<O: StableStorage, L: Layout> Sync for Array<O, L>
where
    O: Sync,
    L: Sync,
{
}

impl<O, L> fmt::Debug for Array<O, L>
where
    O: StableStorage + fmt::Debug,
    O::Cursor: fmt::Debug,
    L: Layout + fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Array")
            .field("cursor", &self.parts.cursor())
            .field("layout", &self.parts.layout())
            .field("owner", &self.owner)
            .finish()
    }
}

impl<O: StableStorage, L: Layout> Array<O, L> {
    pub fn try_new(owner: O, layout: L, zero_position: usize) -> Option<Self> {
        if !layout.is_unique() {
            return None;
        }
        Some(Self {
            parts: ArrayPartsSized::try_root(&owner, layout, zero_position)?,
            owner,
        })
    }

    #[inline]
    pub const fn owner(&self) -> &O {
        &self.owner
    }

    #[inline]
    pub unsafe fn from_raw_parts(parts: RawArrayParts<O::Cursor, L>, owner: O) -> Self {
        Self {
            parts: parts.0,
            owner,
        }
    }

    #[inline]
    pub fn into_parts(self) -> (O, L) {
        (self.owner, self.parts.placed.into_inner())
    }
}

impl<O: StableStorage, L: Layout> Deref for Array<O, L> {
    type Target = ArrayRef<O::Cursor, L>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.parts.as_array_ref()
    }
}

impl<O, L: Layout> DerefMut for Array<O, L>
where
    O: StableStorage + CursorStorageMut,
    O::Cursor: CursorMut,
{
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.parts.as_array_ref_mut()
    }
}

impl<O: StableStorage, L: Layout> Ranked for Array<O, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.parts.layout().ndim()
    }
}

impl<O: StableStorage, L: Layout> IndexSpace for Array<O, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.parts.layout().shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.parts.layout().contains(index)
    }
}

pub fn validate_cursor_storage_layout<S: CursorStorage, L: Layout>(
    storage: &S,
    layout: &L,
    zero_position: usize,
) -> Option<()> {
    validate_nonzero_axis_product(layout.shape())?;

    let cursor_len = storage.cursor_len();
    if zero_position > cursor_len {
        return None;
    }

    if let Some(Extent { min, max }) = layout.extent() {
        let element_span = element_span(min, max)?;
        validate_byte_span::<S::Elem>(element_span)?;
        let min_pos = zero_position.checked_add_signed(min)?;
        let max_pos = zero_position.checked_add_signed(max)?;
        if min_pos >= cursor_len || max_pos >= cursor_len {
            return None;
        }
        return Some(());
    }

    layout.shape().iter_lens().any(|len| len == 0).then_some(())
}

fn validate_nonzero_axis_product<S: Shape + ?Sized>(shape: &S) -> Option<()> {
    let mut product = 1_usize;
    for len in shape.iter_lens() {
        if len != 0 {
            product = product.checked_mul(len)?;
            if product > isize::MAX.unsigned_abs() {
                return None;
            }
        }
    }
    Some(())
}

fn element_span(min: isize, max: isize) -> Option<usize> {
    let span = max.checked_sub(min)?;
    usize::try_from(span).ok()
}

fn validate_byte_span<T>(element_span: usize) -> Option<()> {
    let byte_span = element_span.checked_mul(size_of::<T>())?;
    (byte_span <= isize::MAX.unsigned_abs()).then_some(())
}

struct ShapeDisplay<'a, S: Shape + ?Sized>(&'a S);

impl<S: Shape + ?Sized> fmt::Display for ShapeDisplay<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, len) in self.0.iter_lens().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{len}")?;
        }
        f.write_str("]")
    }
}

#[cold]
#[inline(never)]
#[track_caller]
#[expect(clippy::panic, reason = "panicking shorthand helper")]
fn panic_axis_out_of_bounds(axis: usize, ndim: usize) -> ! {
    panic!("axis {axis} out of bounds for array of rank {ndim}");
}

#[cold]
#[inline(never)]
#[track_caller]
#[expect(clippy::panic, reason = "panicking shorthand helper")]
fn panic_invalid_tile_shape<S: Shape + ?Sized>(op: &str, tile_shape: &S, array_shape: &S) -> ! {
    panic!(
        "invalid {op} shape {} for array of shape {}",
        ShapeDisplay(tile_shape),
        ShapeDisplay(array_shape),
    );
}
