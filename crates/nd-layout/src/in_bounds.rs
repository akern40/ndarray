use crate::{Bounded, Extent, Layout};

pub trait Translate: Copy {
    #[must_use]
    unsafe fn translated(self, offset: isize) -> Self;
}

#[derive(Clone, Copy, Debug)]
pub struct InBounds<P, T> {
    origin: P,
    inner: T,
}

impl<P, T> InBounds<P, T> {
    #[inline]
    pub const unsafe fn new_unchecked(origin: P, inner: T) -> Self {
        Self { origin, inner }
    }

    #[inline]
    pub const fn inner(&self) -> &T {
        &self.inner
    }

    #[inline]
    pub fn into_parts(self) -> (P, T) {
        (self.origin, self.inner)
    }
}

impl<P: Copy, T> InBounds<P, T> {
    #[inline]
    pub const fn origin(&self) -> P {
        self.origin
    }

    #[inline]
    pub const fn as_ref(&self) -> InBounds<P, &T> {
        InBounds {
            origin: self.origin,
            inner: &self.inner,
        }
    }
}

impl<P: Translate, T: Bounded> InBounds<P, T> {
    #[inline]
    pub fn try_map<U, F>(self, transform: F) -> Option<InBounds<P, U>>
    where
        U: Bounded,
        F: FnOnce(T) -> Option<(U, isize)>,
    {
        let parent = self.inner.bounds();
        let (inner, translation) = transform(self.inner)?;
        let Some(child) = inner.bounds() else {
            return Some(InBounds {
                origin: self.origin,
                inner,
            });
        };
        let origin = translated_within(self.origin, parent?, child, translation)?;
        Some(InBounds { origin, inner })
    }
}

impl<P: Translate, L: Layout> InBounds<P, L> {
    #[inline]
    pub fn position(&self, index: &L::Index) -> Option<P> {
        let offset = self.inner.offset(index)?;
        Some(unsafe { self.origin.translated(offset) })
    }
}

#[inline]
fn translated_within<P: Translate>(
    origin: P,
    parent: Extent,
    child: Extent,
    translation: isize,
) -> Option<P> {
    if !parent.contains(&child.shifted(translation)?) {
        return None;
    }
    if translation == 0 {
        return Some(origin);
    }
    parent
        .contains_offset(translation)
        .then(|| unsafe { origin.translated(translation) })
}
