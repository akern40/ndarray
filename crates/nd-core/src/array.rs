use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;
use core::mem::size_of;
use core::ops::{Deref, DerefMut};
use core::ptr;

use nd_layout::{
    Broadcast, CoBroadcast, CoBroadcastTo, ExactChunks, IndexSpace, Indices, IterInOrder, Layout,
    Order, Ranked, Shape, TryFromAxisLens, Windows,
};
use nd_storage::{Cursor, CursorMut, CursorStorage, CursorStorageMut, PtrCursor, StableStorage};

use crate::traversal::collect_mapped_array;
use crate::{
    ArrayUnordIter, ArrayUnordIterMut, AxisView, AxisViewMut, FromArray, Indexed, OffsetIter,
    OffsetIterMut, Tiles, TilesMut, WindowsMut,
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
    const unsafe fn new(cursor: C, layout: L) -> Self {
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
    pub const unsafe fn new(cursor: C, layout: L) -> Self {
        Self(unsafe { ArrayPartsSized::new(cursor, layout) })
    }

    #[inline]
    pub const fn cursor(&self) -> C {
        self.0.cursor
    }

    #[inline]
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
    pub const fn as_array_ref(&self) -> &ArrayRef<C, L> {
        self.0.as_array_ref()
    }

    #[inline]
    pub const unsafe fn as_array_ref_mut(&mut self) -> &mut ArrayRef<C, L> {
        self.0.as_array_ref_mut()
    }

    #[inline]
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
    pub const fn layout(&self) -> &L {
        &self.0.layout
    }

    #[inline]
    pub const fn cursor(&self) -> C {
        self.0.cursor
    }

    #[inline]
    pub fn view(&self) -> ArrayView<'_, C, L>
    where
        L: Clone,
    {
        ArrayView {
            parts: unsafe { ArrayPartsSized::new(self.0.cursor, self.0.layout.clone()) },
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn get(&self, index: &L::Index) -> Option<C::Item<'_>> {
        let offset = self.0.layout.offset(index)?;
        let mut cursor = self.0.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { cursor.read() })
    }

    #[inline]
    pub fn iter_ord(&self, order: Order) -> OffsetIter<'_, C, L> {
        OffsetIter::new(self, order)
    }

    #[inline]
    pub fn indexed_iter(&self, order: Order) -> Indexed<OffsetIter<'_, C, L>, L::Shape>
    where
        L::Shape: Clone,
        Indices<L::Shape>: From<L::Shape> + IterInOrder<L::Shape>,
    {
        let indices = Indices::from(self.0.layout.shape().clone()).iter_in(order);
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
    {
        collect_mapped_array(self, |item| item.borrow().clone(), Some(order))
    }

    pub fn collect_unord<'a, Out>(&'a self) -> Out
    where
        C::Elem: Clone,
        C::Item<'a>: Borrow<C::Elem>,
        Out: FromArray<C::Elem>,
    {
        collect_mapped_array(self, |item| item.borrow().clone(), None)
    }
}

impl<C: CursorMut, L: Layout> ArrayRef<C, L> {
    #[inline]
    pub fn view_mut(&mut self) -> ArrayViewMut<'_, C, L>
    where
        L: Clone,
    {
        ArrayViewMut {
            parts: unsafe { ArrayPartsSized::new(self.0.cursor, self.0.layout.clone()) },
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn get_mut(&mut self, index: &L::Index) -> Option<C::ItemMut<'_>> {
        let offset = self.0.layout.offset(index)?;
        let mut cursor = self.0.cursor;
        unsafe { cursor.advance(offset) };
        Some(unsafe { cursor.read_mut() })
    }

    #[inline]
    pub fn iter_ord_mut(&mut self, order: Order) -> OffsetIterMut<'_, C, L> {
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
    {
        let indices = Indices::from(self.0.layout.shape().clone()).iter_in(order);
        Indexed::new(self.iter_ord_mut(order), indices)
    }

    #[inline]
    pub fn try_axis_mut(&mut self, axis: usize) -> Option<AxisViewMut<'_, C, L>> {
        AxisViewMut::new(self, axis)
    }

    #[inline]
    #[track_caller]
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
    pub fn try_axis(&self, axis: usize) -> Option<AxisView<'_, C, L>> {
        AxisView::new(self, axis)
    }

    #[inline]
    #[track_caller]
    pub fn axis(&self, axis: usize) -> AxisView<'_, C, L> {
        let Some(view) = self.try_axis(axis) else {
            panic_axis_out_of_bounds(axis, self.0.layout.shape().ndim());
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
        let (outer, inner) = self.0.layout.exact_chunks_plan(chunk_shape)?.into_parts();
        Some(Tiles::new(self.0.cursor, outer, inner))
    }

    #[inline]
    #[track_caller]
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
    pub fn try_exact_chunks_mut(
        &mut self,
        chunk_shape: &L::Shape,
    ) -> Option<TilesMut<'_, C, L::Outer, L::Chunk>> {
        let (outer, inner) = self.0.layout.exact_chunks_plan(chunk_shape)?.into_parts();
        Some(unsafe { TilesMut::new(self.0.cursor, outer, inner) })
    }

    #[inline]
    #[track_caller]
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
    pub fn try_windows(
        &self,
        window_shape: &L::Shape,
    ) -> Option<Tiles<'_, C, L::Outer, L::Window>> {
        let (outer, inner) = self.0.layout.windows_plan(window_shape)?.into_parts();
        Some(Tiles::new(self.0.cursor, outer, inner))
    }

    #[inline]
    #[track_caller]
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
    pub fn try_windows_mut(
        &mut self,
        window_shape: &L::Shape,
    ) -> Option<WindowsMut<'_, C, L::Outer, L::Window>> {
        let (outer, inner) = self.0.layout.windows_plan(window_shape)?.into_parts();
        Some(unsafe { WindowsMut::new(self.0.cursor, outer, inner, Order::RowMajor) })
    }

    #[inline]
    #[track_caller]
    pub fn windows_mut(
        &mut self,
        window_shape: &L::Shape,
    ) -> WindowsMut<'_, C, L::Outer, L::Window> {
        let Some(plan) = self.0.layout.windows_plan(window_shape) else {
            panic_invalid_tile_shape("windows_mut", window_shape, self.0.layout.shape());
        };
        let (outer, inner) = plan.into_parts();
        unsafe { WindowsMut::new(self.0.cursor, outer, inner, Order::RowMajor) }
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
    #[inline]
    pub fn broadcast_to<T: Shape>(self, target: T) -> Option<ArrayView<'a, C, L::Broadcasted>>
    where
        L: Broadcast<T>,
    {
        validate_nonzero_axis_product(&target)?;
        let (cursor, layout) = self.into_parts();
        let layout = layout.broadcast_to(target)?;
        Some(unsafe { ArrayView::from_raw_parts(cursor, layout) })
    }

    pub fn try_new<S>(storage: &'a S, layout: L, zero_position: usize) -> Option<Self>
    where
        S: CursorStorage<Cursor = C>,
    {
        validate_cursor_storage_layout(storage, &layout, zero_position)?;
        let cursor = unsafe { storage.cursor_at(zero_position) };
        Some(Self {
            parts: unsafe { ArrayPartsSized::new(cursor, layout) },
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
        (self.parts.cursor, self.parts.layout)
    }
}

impl<'a, T, L: Layout> ArrayView<'a, PtrCursor<T>, L> {
    pub fn try_from_slice(slice: &'a [T], layout: L, zero_position: usize) -> Option<Self> {
        validate_cursor_storage_layout(&slice, &layout, zero_position)?;
        let cursor = unsafe { slice.cursor_at(zero_position) };
        Some(Self {
            parts: unsafe { ArrayPartsSized::new(cursor, layout) },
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

pub trait CoBroadcastViews {
    type Output;

    fn co_broadcast(self) -> Option<Self::Output>;
}

pub trait CoBroadcastViewsTo<T: TryFromAxisLens> {
    type Output;

    fn co_broadcast_to(self) -> Option<Self::Output>;
}

macro_rules! impl_co_broadcast_views {
    (($z:lifetime, $cz:ident, $lz:ident, $last:ident, $before_last:ty, $target:ident);
        ($a:lifetime, $ca:ident, $la:ident, $first:ident)
        $(, ($b:lifetime, $cb:ident, $lb:ident, $view:ident, $prev:ty, $next:ident))*
    ) => {
        impl<$a, $($b,)* $z, $ca, $($cb,)* $cz, $la, $($lb, $next,)* $lz, $target>
            CoBroadcastViews
            for (ArrayView<$a, $ca, $la>, $(ArrayView<$b, $cb, $lb>,)* ArrayView<$z, $cz, $lz>)
        where
            $ca: Cursor,
            $la: Broadcast<$target>,
            $(
                $cb: Cursor,
                $lb: Broadcast<$target>,
                $prev: CoBroadcast<$lb::Shape, Output = $next>,
                $next: Shape,
            )*
            $cz: Cursor,
            $lz: Broadcast<$target>,
            $before_last: CoBroadcast<$lz::Shape, Output = $target>,
            $target: Shape + Clone,
        {
            type Output = (
                ArrayView<$a, $ca, $la::Broadcasted>,
                $(ArrayView<$b, $cb, $lb::Broadcasted>,)*
                ArrayView<$z, $cz, $lz::Broadcasted>,
            );

            fn co_broadcast(self) -> Option<Self::Output> {
                let ($first, $($view,)* $last) = self;
                let target = $first.shape();
                $(let target = target.co_broadcast($view.shape())?;)*
                let target = target.co_broadcast($last.shape())?;
                Some((
                    $first.broadcast_to(target.clone())?,
                    $($view.broadcast_to(target.clone())?,)*
                    $last.broadcast_to(target)?,
                ))
            }
        }

        impl<$a, $($b,)* $z, $ca, $($cb,)* $cz, $la, $($lb,)* $lz, T>
            CoBroadcastViewsTo<T>
            for (ArrayView<$a, $ca, $la>, $(ArrayView<$b, $cb, $lb>,)* ArrayView<$z, $cz, $lz>)
        where
            T: TryFromAxisLens + Clone,
            $ca: Cursor,
            $la: Broadcast<T>,
            $($cb: Cursor, $lb: Broadcast<T>,)*
            $cz: Cursor,
            $lz: Broadcast<T>,
        {
            type Output = (
                ArrayView<$a, $ca, $la::Broadcasted>,
                $(ArrayView<$b, $cb, $lb::Broadcasted>,)*
                ArrayView<$z, $cz, $lz::Broadcasted>,
            );

            fn co_broadcast_to(self) -> Option<Self::Output> {
                let ($first, $($view,)* $last) = self;
                let target = $first.shape();
                $(let target = target.co_broadcast_to::<T>($view.shape())?;)*
                let target = target.co_broadcast_to::<T>($last.shape())?;
                Some((
                    $first.broadcast_to(target.clone())?,
                    $($view.broadcast_to(target.clone())?,)*
                    $last.broadcast_to(target)?,
                ))
            }
        }
    };
}

macro_rules! impl_co_broadcast_arities {
    ([$($views:tt),+] ($b:lifetime, $cb:ident, $lb:ident, $view:ident, $prev:ty, $next:ident) $($rest:tt)*) => {
        impl_co_broadcast_views!(($b, $cb, $lb, $view, $prev, $next); $($views),+);
        impl_co_broadcast_arities!([$($views),+, ($b, $cb, $lb, $view, $prev, $next)] $($rest)*);
    };
    ([$($views:tt),+]) => {};
}

impl_co_broadcast_arities!(
    [('a, C0, L0, a)]
    ('b, C1, L1, b, L0::Shape, S1)
    ('c, C2, L2, c, S1, S2)
    ('d, C3, L3, d, S2, S3)
    ('e, C4, L4, e, S3, S4)
    ('f, C5, L5, f, S4, S5)
    ('g, C6, L6, g, S5, S6)
    ('h, C7, L7, h, S6, S7)
    ('i, C8, L8, i, S7, S8)
    ('j, C9, L9, j, S8, S9)
    ('k, C10, L10, k, S9, S10)
    ('l, C11, L11, l, S10, S11)
);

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
            parts: unsafe { ArrayPartsSized::new(cursor, layout) },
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
        (self.parts.cursor, self.parts.layout)
    }
}

impl<'a, T, L: Layout> ArrayViewMut<'a, PtrCursor<T>, L> {
    pub fn try_from_slice(mut slice: &'a mut [T], layout: L, zero_position: usize) -> Option<Self> {
        if !layout.is_unique() {
            return None;
        }
        validate_cursor_storage_layout(&slice, &layout, zero_position)?;
        let cursor = unsafe { slice.cursor_at_mut(zero_position) };
        Some(Self {
            parts: unsafe { ArrayPartsSized::new(cursor, layout) },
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
    pub fn try_new(owner: O, layout: L, zero_position: usize) -> Option<Self> {
        if !layout.is_unique() {
            return None;
        }
        validate_cursor_storage_layout(&owner, &layout, zero_position)?;
        let cursor = unsafe { owner.cursor_at(zero_position) };
        Some(Self {
            parts: unsafe { ArrayPartsSized::new(cursor, layout) },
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

    for offset in layout.offsets(Order::RowMajor) {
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
