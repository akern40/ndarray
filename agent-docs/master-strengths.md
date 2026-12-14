# What ndarray master got right

These notes are a counterweight to the pivot-critical documents in this directory. The rewrite exists
because master's internals resisted incremental repair, but many of master's *design answers* were correct,
sometimes ahead of their time, and the rewrite risks relearning them the hard way if they are not recorded.
Temporary working notes, not authoritative documentation.

## Iteration and order semantics

- **`Zip`'s contract is explicitly unordered.** The docs state "the order elements are visited is not
  specified." This is the right default contract for elementwise operations: it reserves the implementation's
  freedom to exploit memory layout, and it is exactly the unordered/ordered split the rewrite now builds
  deliberately. Master arrived at it first.
- **Order parameters live only on linearization operations.** `flatten_with_order`, `reshape`/
  `to_shape_order` are the only places `Order` appears at a call site — operations where the element sequence
  *is* the output. Iteration has no order parameter at all; `.iter()` is always logical row-major. Read
  generously, master already implements "canonical logical order + explicit order at output boundaries."
- **Runtime memory evidence should steer traversal.** The `layout_tendency` mechanism in `Zip` (sum C-vs-F
  preference across inputs, pick a direction) is crude — one bit of information for a per-axis decision — but
  the instinct is correct: measure the memory, then choose the traversal. `ZipPlan`'s per-axis stride-cost
  voting in nd-zip is the descendant of this idea with the resolution turned up.
- **Lanes as a first-class vocabulary.** `lanes(axis)`, `rows()`, `columns()` — traversing an array as an
  outer iteration of inner lines — is the correct decomposition for both vectorization and cache behavior,
  and users understand it. The rewrite's lane plans are a formalization, not a new invention.

## Type and ownership architecture

- **One `ArrayBase<S, D>` for all ownership modes.** Owned, shared (`Arc`), immutable view, and mutable view
  are one type parameterized by storage. Methods are written once and apply uniformly; conversions are
  cheap. The alternative zoo of distinct types (faer's `Mat`/`MatRef`/`MatMut` notwithstanding) duplicates
  APIs and forces users to convert explicitly.
- **Cheap, pervasive views.** Views are the primary currency, not an afterthought: slicing produces views
  with arbitrary strides including negative ones, and nearly every operation accepts views transparently.
- **`s![]` as a uniform slicing vocabulary.** One macro covering ranges, steps, reversal, new axes, and
  collapsing indices. Imperfect (macro hygiene, learning curve) but the *uniformity* is the win.
- **Full affine generality.** Negative strides, step slicing, reversed axes, broadcasting with zero strides —
  master never special-cased "normal" memory in its core representation. The cost was real (every consumer
  must handle the general case) but so is the expressive power: transpose, flip, and stride are free.
- **`CowArray` / copy-avoiding reshapes.** `to_shape` returns a view when the memory allows and copies only
  when it must. Preserving this copy-avoidance discipline is easy to lose in a rewrite.
- **Shared ownership via `ArcArray`.** Cheap clones, copy-on-write mutation, and thread-safe sharing in one
  representation — a large fraction of real-world usage patterns.

## Producer abstraction

- **`NdProducer` heterogeneity.** Zip is not array-with-array: producers yield different item types, and
  lanes producers (`rows()`) yield views. Elementwise traversal generalized over "things with a shape that
  can produce items in lockstep" is the right abstraction, and nd-zip's `Producer` trait is its direct heir.
- **Split-based parallelization.** `Zip` splitting along axes for rayon — divide the index space, not the
  memory — is correct for arbitrary strides and composes with the unordered contract. nd-zip already carries
  this forward via `split_at`.

## Things to verify rather than assume

- Whether `iter()`'s logical-order guarantee is load-bearing in practice: how much user code depends on it
  versus how much would be fine unordered. Master's docs are clear, but user behavior may not be.
- The blast radius of silent memory-order iteration in master: which operations are unordered in practice
  that users plausibly believe are ordered. If the list is short, the critique of master's heuristics should
  be softer.
- Whether broadcasting-in-zip semantics (shape extension rather than strict equality) is needed; nd-zip
  currently requires equal shapes.
