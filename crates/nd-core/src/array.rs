use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;
use core::mem::size_of;
use core::ops::{Deref, DerefMut};
use core::ptr;

use nd_layout::{ExactChunks, IndexSpace, Indices, IndicesIter, Layout, Ranked, Shape, Windows};
use nd_storage::{Cursor, CursorMut, CursorStorage, CursorStorageMut, PtrCursor, StableStorage};

use crate::traversal::collect_mapped_array;
use crate::{
    AxisView, AxisViewMut, FromArray, Indexed, Map, OffsetIter, OffsetIterMut, Tiles, TilesMut,
    WindowsMut,
};

#[derive(Clone, Copy)]
struct ArrayParts<C: Cursor, L: Layout, Tail: ?Sized> {
    cursor: C,
    layout: L,
    _dst: Tail,
}

type ArrayPartsSized<C, L> = ArrayParts<C, L, [(); 0]>;
type ArrayPartsUnsized<C, L> = ArrayParts<C, L, [()]>;

impl<C: Cursor, L: Layout> ArrayPartsSized<C, L> {
    #[inline]
    const fn new(cursor: C, layout: L) -> Self {
        Self {
            cursor,
            layout,
            _dst: [],
        }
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
            .field("cursor", &self.cursor)
            .field("layout", &self.layout)
            .finish()
    }
}

#[derive(Clone, Copy)]
pub struct RawArrayParts<C: Cursor, L: Layout>(ArrayPartsSized<C, L>);

impl<C: Cursor, L: Layout> RawArrayParts<C, L> {
    #[inline]
    #[must_use]
    pub const unsafe fn new(cursor: C, layout: L) -> Self {
        Self(ArrayPartsSized::new(cursor, layout))
    }

    #[inline]
    #[must_use]
    pub const fn cursor(&self) -> C {
        self.0.cursor
    }

    #[inline]
    #[must_use]
    pub const fn layout(&self) -> &L {
        &self.0.layout
    }

    #[inline]
    pub const unsafe fn set_cursor(&mut self, cursor: C) {
        self.0.cursor = cursor;
    }

    #[inline]
    pub unsafe fn set_parts(&mut self, cursor: C, layout: L) {
        self.0.cursor = cursor;
        self.0.layout = layout;
    }

    #[inline]
    #[must_use]
    pub const fn as_array_ref(&self) -> &ArrayRef<C, L> {
        self.0.as_array_ref()
    }

    #[inline]
    #[must_use]
    pub const unsafe fn as_array_ref_mut(&mut self) -> &mut ArrayRef<C, L> {
        self.0.as_array_ref_mut()
    }

    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (C, L) {
        (self.0.cursor, self.0.layout)
    }
}

impl<C: Cursor + fmt::Debug, L: Layout + fmt::Debug> fmt::Debug for RawArrayParts<C, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawArrayParts")
            .field("cursor", &self.0.cursor)
            .field("layout", &self.0.layout)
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
            .field("cursor", &self.0.cursor)
            .field("layout", &self.0.layout)
            .finish()
    }
}

impl<C: Cursor, L: Layout> ArrayRef<C, L> {
    #[inline]
    #[must_use]
    pub const fn layout(&self) -> &L {
        &self.0.layout
    }

    #[inline]
    #[must_use]
    pub const fn cursor(&self) -> C {
        self.0.cursor
    }

    #[inline]
    #[must_use]
    pub fn view(&self) -> ArrayView<'_, C, L>
    where
        L: Clone,
    {
        ArrayView {
            parts: ArrayPartsSized::new(self.0.cursor, self.0.layout.clone()),
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub fn get(&self, index: &L::Index) -> Option<C::Item<'_>> {
        let offset = self.0.layout.offset(index)?;
        let mut cursor = self.0.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { cursor.read() })
    }

    #[inline]
    #[must_use]
    pub fn iter(&self) -> OffsetIter<'_, C, L> {
        OffsetIter::new(self)
    }

    #[inline]
    #[must_use]
    pub fn indexed_iter(&self) -> Indexed<OffsetIter<'_, C, L>, L::Shape>
    where
        L::Shape: Clone,
        Indices<L::Shape>: From<L::Shape> + IntoIterator<IntoIter = IndicesIter<L::Shape>>,
    {
        let indices = Indices::from(self.0.layout.shape().clone());
        Indexed::new(self.iter(), indices)
    }

    #[inline]
    pub fn for_each<'a, F>(&'a self, mut f: F)
    where
        F: FnMut(C::Item<'a>),
    {
        let base = self.0.cursor;
        self.0
            .layout
            .fold_unordered_runs((), |(), offset, len, stride| {
                let mut cursor = base;
                unsafe { cursor.advance(offset) };
                unsafe { cursor.fold_run(len, stride, (), |(), item| f(item)) }
            });
    }

    #[inline]
    #[must_use]
    pub fn reduce<'a, B, F>(&'a self, init: B, mut f: F) -> B
    where
        F: FnMut(B, C::Item<'a>) -> B,
    {
        let base = self.0.cursor;
        self.0
            .layout
            .fold_unordered_runs(init, |acc, offset, len, stride| {
                let mut cursor = base;
                unsafe { cursor.advance(offset) };
                unsafe { cursor.fold_run(len, stride, acc, &mut f) }
            })
    }

    #[inline]
    #[must_use]
    pub fn fold<'a, B, F>(&'a self, init: B, mut f: F) -> B
    where
        F: FnMut(B, C::Item<'a>) -> B,
    {
        let base = self.0.cursor;
        self.0
            .layout
            .fold_ordered_runs(init, |acc, offset, len, stride| {
                let mut cursor = base;
                unsafe { cursor.advance(offset) };
                unsafe { cursor.fold_run(len, stride, acc, &mut f) }
            })
    }

    #[must_use]
    pub const fn map<'a, U, F>(&'a self, f: F) -> Map<'a, C, L, F>
    where
        F: FnMut(C::Item<'a>) -> U,
    {
        Map::new(self, f)
    }

    #[must_use]
    pub fn collect<'a, Out>(&'a self) -> Out
    where
        C::Elem: Clone,
        C::Item<'a>: Borrow<C::Elem>,
        Out: FromArray<C::Elem>,
    {
        collect_mapped_array(self, |item| item.borrow().clone())
    }
}

impl<C: CursorMut, L: Layout> ArrayRef<C, L> {
    #[inline]
    #[must_use]
    pub fn view_mut(&mut self) -> ArrayViewMut<'_, C, L>
    where
        L: Clone,
    {
        ArrayViewMut {
            parts: ArrayPartsSized::new(self.0.cursor, self.0.layout.clone()),
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, index: &L::Index) -> Option<C::ItemMut<'_>> {
        let offset = self.0.layout.offset(index)?;
        let mut cursor = self.0.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { cursor.read_mut() })
    }

    #[inline]
    #[must_use]
    pub fn iter_mut(&mut self) -> OffsetIterMut<'_, C, L> {
        OffsetIterMut::new(self)
    }

    #[inline]
    #[must_use]
    pub fn indexed_iter_mut(&mut self) -> Indexed<OffsetIterMut<'_, C, L>, L::Shape>
    where
        L::Shape: Clone,
        Indices<L::Shape>: From<L::Shape> + IntoIterator<IntoIter = IndicesIter<L::Shape>>,
    {
        let indices = Indices::from(self.0.layout.shape().clone());
        Indexed::new(self.iter_mut(), indices)
    }

    #[inline]
    #[must_use]
    pub fn try_axis_mut(&mut self, axis: usize) -> Option<AxisViewMut<'_, C, L>> {
        AxisViewMut::new(self, axis)
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn axis_mut(&mut self, axis: usize) -> AxisViewMut<'_, C, L> {
        let ndim = self.0.layout.shape().ndim();
        let Some(view) = self.try_axis_mut(axis) else {
            panic_axis_out_of_bounds(axis, ndim);
        };
        view
    }
}

impl<C: Cursor, L: Layout> ArrayRef<C, L> {
    #[inline]
    #[must_use]
    pub fn try_axis(&self, axis: usize) -> Option<AxisView<'_, C, L>> {
        AxisView::new(self, axis)
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn axis(&self, axis: usize) -> AxisView<'_, C, L> {
        let Some(view) = self.try_axis(axis) else {
            panic_axis_out_of_bounds(axis, self.0.layout.shape().ndim());
        };
        view
    }
}

impl<C: Cursor, L: ExactChunks> ArrayRef<C, L> {
    #[inline]
    #[must_use]
    pub fn try_exact_chunks(
        &self,
        chunk_shape: &L::Shape,
    ) -> Option<Tiles<'_, C, L::Outer, L::Chunk>> {
        let (outer, inner) = self.0.layout.exact_chunks_plan(chunk_shape)?.into_parts();
        Some(Tiles::new(self.0.cursor, outer, inner))
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn exact_chunks(&self, chunk_shape: &L::Shape) -> Tiles<'_, C, L::Outer, L::Chunk> {
        let Some(plan) = self.0.layout.exact_chunks_plan(chunk_shape) else {
            panic_invalid_tile_shape("exact_chunks", chunk_shape, self.0.layout.shape());
        };
        let (outer, inner) = plan.into_parts();
        Tiles::new(self.0.cursor, outer, inner)
    }
}

impl<C: CursorMut, L: ExactChunks> ArrayRef<C, L> {
    #[inline]
    #[must_use]
    pub fn try_exact_chunks_mut(
        &mut self,
        chunk_shape: &L::Shape,
    ) -> Option<TilesMut<'_, C, L::Outer, L::Chunk>> {
        let (outer, inner) = self.0.layout.exact_chunks_plan(chunk_shape)?.into_parts();
        Some(unsafe { TilesMut::new(self.0.cursor, outer, inner) })
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn exact_chunks_mut(
        &mut self,
        chunk_shape: &L::Shape,
    ) -> TilesMut<'_, C, L::Outer, L::Chunk> {
        let Some(plan) = self.0.layout.exact_chunks_plan(chunk_shape) else {
            panic_invalid_tile_shape("exact_chunks_mut", chunk_shape, self.0.layout.shape());
        };
        let (outer, inner) = plan.into_parts();
        unsafe { TilesMut::new(self.0.cursor, outer, inner) }
    }
}

impl<C: Cursor, L: Windows> ArrayRef<C, L> {
    #[inline]
    #[must_use]
    pub fn try_windows(
        &self,
        window_shape: &L::Shape,
    ) -> Option<Tiles<'_, C, L::Outer, L::Window>> {
        let (outer, inner) = self.0.layout.windows_plan(window_shape)?.into_parts();
        Some(Tiles::new(self.0.cursor, outer, inner))
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn windows(&self, window_shape: &L::Shape) -> Tiles<'_, C, L::Outer, L::Window> {
        let Some(plan) = self.0.layout.windows_plan(window_shape) else {
            panic_invalid_tile_shape("windows", window_shape, self.0.layout.shape());
        };
        let (outer, inner) = plan.into_parts();
        Tiles::new(self.0.cursor, outer, inner)
    }
}

impl<C: CursorMut, L: Windows> ArrayRef<C, L> {
    #[inline]
    #[must_use]
    pub fn try_windows_mut(
        &mut self,
        window_shape: &L::Shape,
    ) -> Option<WindowsMut<'_, C, L::Outer, L::Window>> {
        let (outer, inner) = self.0.layout.windows_plan(window_shape)?.into_parts();
        Some(unsafe { WindowsMut::new(self.0.cursor, outer, inner) })
    }

    #[inline]
    #[track_caller]
    #[must_use]
    pub fn windows_mut(
        &mut self,
        window_shape: &L::Shape,
    ) -> WindowsMut<'_, C, L::Outer, L::Window> {
        let Some(plan) = self.0.layout.windows_plan(window_shape) else {
            panic_invalid_tile_shape("windows_mut", window_shape, self.0.layout.shape());
        };
        let (outer, inner) = plan.into_parts();
        unsafe { WindowsMut::new(self.0.cursor, outer, inner) }
    }
}

impl<'a, C: Cursor, L: Layout> IntoIterator for &'a ArrayRef<C, L> {
    type Item = C::Item<'a>;
    type IntoIter = OffsetIter<'a, C, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, C: CursorMut, L: Layout> IntoIterator for &'a mut ArrayRef<C, L> {
    type Item = C::ItemMut<'a>;
    type IntoIter = OffsetIterMut<'a, C, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<C: Cursor, L: Layout> Ranked for ArrayRef<C, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.0.layout.ndim()
    }
}

impl<C: Cursor, L: Layout> IndexSpace for ArrayRef<C, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.0.layout.shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.0.layout.contains(index)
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
            .field("cursor", &self.parts.cursor)
            .field("layout", &self.parts.layout)
            .finish()
    }
}

impl<'a, C: Cursor, L: Layout> ArrayView<'a, C, L> {
    #[must_use]
    pub fn try_new<S>(storage: &'a S, layout: L, zero_position: usize) -> Option<Self>
    where
        S: CursorStorage<Cursor = C>,
    {
        validate_cursor_storage_layout(storage, &layout, zero_position)?;
        let cursor = unsafe { storage.cursor_at(zero_position) };
        Some(Self {
            parts: ArrayPartsSized::new(cursor, layout),
            _marker: PhantomData,
        })
    }

    #[inline]
    #[must_use]
    pub const unsafe fn from_raw_parts(cursor: C, layout: L) -> Self {
        Self {
            parts: ArrayPartsSized::new(cursor, layout),
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (C, L) {
        (self.parts.cursor, self.parts.layout)
    }
}

impl<'a, T, L: Layout> ArrayView<'a, PtrCursor<T>, L> {
    #[must_use]
    pub fn try_from_slice(slice: &'a [T], layout: L, zero_position: usize) -> Option<Self> {
        validate_cursor_storage_layout(&slice, &layout, zero_position)?;
        let cursor = unsafe { slice.cursor_at(zero_position) };
        Some(Self {
            parts: ArrayPartsSized::new(cursor, layout),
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

impl<'a, C: Cursor, L: Layout> IntoIterator for &'a ArrayView<'_, C, L> {
    type Item = C::Item<'a>;
    type IntoIter = OffsetIter<'a, C, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<C: Cursor, L: Layout> Ranked for ArrayView<'_, C, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.parts.layout.ndim()
    }
}

impl<C: Cursor, L: Layout> IndexSpace for ArrayView<'_, C, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.parts.layout.shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.parts.layout.contains(index)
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
            .field("cursor", &self.parts.cursor)
            .field("layout", &self.parts.layout)
            .finish()
    }
}

impl<'a, C: CursorMut, L: Layout> ArrayViewMut<'a, C, L> {
    #[must_use]
    pub fn try_new<S>(storage: &'a mut S, layout: L, zero_position: usize) -> Option<Self>
    where
        S: CursorStorageMut<Cursor = C>,
    {
        if !layout.is_unique() {
            return None;
        }
        validate_cursor_storage_layout(storage, &layout, zero_position)?;
        let cursor = unsafe { storage.cursor_at_mut(zero_position) };
        Some(Self {
            parts: ArrayPartsSized::new(cursor, layout),
            _marker: PhantomData,
        })
    }

    #[inline]
    #[must_use]
    pub const unsafe fn from_raw_parts(cursor: C, layout: L) -> Self {
        Self {
            parts: ArrayPartsSized::new(cursor, layout),
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (C, L) {
        (self.parts.cursor, self.parts.layout)
    }
}

impl<'a, T, L: Layout> ArrayViewMut<'a, PtrCursor<T>, L> {
    #[must_use]
    pub fn try_from_slice(mut slice: &'a mut [T], layout: L, zero_position: usize) -> Option<Self> {
        if !layout.is_unique() {
            return None;
        }
        validate_cursor_storage_layout(&slice, &layout, zero_position)?;
        let cursor = unsafe { slice.cursor_at_mut(zero_position) };
        Some(Self {
            parts: ArrayPartsSized::new(cursor, layout),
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

impl<'a, C: CursorMut, L: Layout> IntoIterator for &'a ArrayViewMut<'_, C, L> {
    type Item = C::Item<'a>;
    type IntoIter = OffsetIter<'a, C, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, C: CursorMut, L: Layout> IntoIterator for &'a mut ArrayViewMut<'_, C, L> {
    type Item = C::ItemMut<'a>;
    type IntoIter = OffsetIterMut<'a, C, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<C: CursorMut, L: Layout> Ranked for ArrayViewMut<'_, C, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.parts.layout.ndim()
    }
}

impl<C: CursorMut, L: Layout> IndexSpace for ArrayViewMut<'_, C, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.parts.layout.shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.parts.layout.contains(index)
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
            .field("cursor", &self.parts.cursor)
            .field("layout", &self.parts.layout)
            .field("owner", &self.owner)
            .finish()
    }
}

impl<O: StableStorage, L: Layout> Array<O, L> {
    #[must_use]
    pub fn try_new(owner: O, layout: L, zero_position: usize) -> Option<Self> {
        if !layout.is_unique() {
            return None;
        }
        validate_cursor_storage_layout(&owner, &layout, zero_position)?;
        let cursor = unsafe { owner.cursor_at(zero_position) };
        Some(Self {
            parts: ArrayPartsSized::new(cursor, layout),
            owner,
        })
    }

    #[inline]
    #[must_use]
    pub const fn owner(&self) -> &O {
        &self.owner
    }

    #[inline]
    #[must_use]
    pub unsafe fn from_raw_parts(parts: RawArrayParts<O::Cursor, L>, owner: O) -> Self {
        Self {
            parts: parts.0,
            owner,
        }
    }

    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (O, L) {
        (self.owner, self.parts.layout)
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

impl<'a, O: StableStorage, L: Layout> IntoIterator for &'a Array<O, L>
where
    O::Cursor: 'a,
{
    type Item = <O::Cursor as Cursor>::Item<'a>;
    type IntoIter = OffsetIter<'a, O::Cursor, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, O, L: Layout> IntoIterator for &'a mut Array<O, L>
where
    O: StableStorage + CursorStorageMut,
    O::Cursor: CursorMut + 'a,
{
    type Item = <O::Cursor as CursorMut>::ItemMut<'a>;
    type IntoIter = OffsetIterMut<'a, O::Cursor, L>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<O: StableStorage, L: Layout> Ranked for Array<O, L> {
    type NDim = L::NDim;

    fn ndim(&self) -> usize {
        self.parts.layout.ndim()
    }
}

impl<O: StableStorage, L: Layout> IndexSpace for Array<O, L> {
    type Shape = L::Shape;
    type Index = L::Index;

    fn shape(&self) -> &Self::Shape {
        self.parts.layout.shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.parts.layout.contains(index)
    }
}

#[must_use]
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

    if let Some((min, max)) = layout.offset_bounds() {
        let element_span = element_span(min, max)?;
        validate_byte_span::<S::Elem>(element_span)?;
        let min_pos = storage.displace(zero_position, min)?;
        let max_pos = storage.displace(zero_position, max)?;
        if min_pos >= cursor_len || max_pos >= cursor_len {
            return None;
        }
        if storage.is_dense() {
            return Some(());
        }
    }

    if layout.shape().iter_lens().any(|len| len == 0) {
        storage.displace(zero_position, 0)?;
        return Some(());
    }

    for offset in layout.offsets() {
        let position = storage.displace(zero_position, offset)?;
        if position >= cursor_len || !storage.contains_position(position) {
            return None;
        }
    }

    Some(())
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
