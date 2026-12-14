# API strata: explicit choice in the inner crates, defaults in the facades

Decision record from the 2025-12 design discussion, extending `iteration-order.md`. Temporary working
notes, not authoritative documentation.

## The false dichotomy

The ordered-default vs unordered-default debate assumed one API surface had to serve both casual
users and performance-critical implementors. It does not: the crates are layered, and the two
audiences live in different layers.

- **Inner crates** (the current `nd-*` machinery: nd-core, nd-zip, nd-layout, ...) serve implementors
  and power users. Within this API boundary, choices must be *explicit*. There is no canonical
  ordering — you have to choose. No bare iteration, no bare `fold`; ordering is selected at traversal
  construction (`iter_ord` / `iter_unord` was the sketch, names TBD).
- **Facades** (planned `nd-array`, and possibly `nd-numpy` for a NumPy-compatible surface) are where
  user expectations live, and therefore where defaults belong. Facade decisions are deferred and do
  not contaminate the machinery.

The inner libraries may be rebranded under a new *name* (not yet chosen, not yet in code) precisely
to break pattern-matching to ndarray/NumPy/std-iterator expectations: users should approach them as
a new thing with its own vocabulary, not as a variant of something they know.

## The meta-principle

When wrestling with namings, defaults, or which operation should be "the bare one," we are likely
failing to externalize a decision *once*. In this case: the ordering choice wanted to be made once
at traversal construction, not re-decided per method — which is why the `_unordered` suffix-doubling
of every operation (`fold_unordered`, `for_each_unordered`, ...) felt wrong. Ordering is a property
of the traversal object, not of the operations downstream of it — the same reason `Iterator::fold`
needs no ordering parameter in std.

## Consequences for design

- Iteration in the inner crates should be reified as *engines*: objects obtained by choosing an
  ordering (and eventually other traversal parameters) that then support fast internal-iteration
  consumption (`fold`, `for_each` on the engine itself). Pull iteration (`next`) is the slow
  correctness fallback only — the pivot measurements (~2.6µs fold-style vs ~34µs pull-style) forbid
  making `Iterator::next` the primary protocol.
- "Ordered" still needs a definition even though nothing is canonical-by-default: it means
  row-major lexicographic enumeration of the index space, independent of memory. The semantics from
  `iteration-order.md` (metadata-determinism, reduction grouping, no pointer-value dependence) apply
  unchanged — they are properties of the machinery, not of any default.
- Lazy evaluation composes naturally: a lazy expression is just another thing you can request an
  ordered or unordered traversal of; fusion makes ordering internally unobservable, and
  materialization can scatter unordered execution into ordered output positions.
- Nothing implemented so far is wasted: canonical-ordered zip enumeration, ordered `fold`/`for_each`
  on `ArrayRef` are needed semantics regardless of what the methods are eventually named.

## Codename candidates for the inner machinery

- **weft** — the threads carried across the warp in weaving; arrays as woven memory, lanes as the
  warp. Short, distinctive, domain-evocative. (Note: `loom` is taken by the concurrency-testing
  crate, and `warp` by the web framework; `weft` appears free.)
- **tartan** — a woven grid pattern; memorable, playful, grid-shaped.
- **raster** — raster scan order literally *is* row-major lexicographic enumeration; domain-correct,
  though it carries graphics connotations.
- **lattice** — a regular grid with mathematical resonance; somewhat generic, possible crate-name
  collisions.
- **heddle** — the loom part that separates warp threads; obscure but distinctive and unclaimed.
