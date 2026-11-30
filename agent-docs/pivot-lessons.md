# Lessons from the storage/layout composition experiments

These notes record why the rewrite pivoted away from arbitrary storage/layout composition and back toward
strided, contiguous-memory CPU arrays. They are temporary working notes, not authoritative documentation.

## Performance lessons

- Uniform positional iteration is correct but far too slow as the primary execution model. Representative
  elementwise traversals were roughly 25-60 times slower than optimized contiguous traversal.
- Contiguity must survive into concrete iterator implementations. If contiguity is rediscovered for every
  element, or erased by an abstraction boundary, optimized loops do not materialize.
- Internal iteration is fundamentally different from external pull iteration. The same paged traversal was
  roughly 2.6 microseconds under fold-style consumption and roughly 34 microseconds under repeated `next`.
  Efficient producers therefore cannot treat `Iterator::next` as the only performance protocol.
- Reference and lane representations are part of performance. Preserving an associated reference or lane
  type can matter as much as preserving contiguity.
- Collecting through a generic iterator is not the same problem as folding through it. Materialization,
  lane construction, and external iteration each need separate attention.

## Composition lessons

- Layout and storage are sufficient correctness primitives, but performance belongs to their intersection.
  A layout can expose contiguous displacement structure and storage can expose contiguous access fragments,
  yet the useful fast path exists only where those structures overlap.
- The run-evidence experiment did work in a narrow domain: strided and regular blocked layouts could share
  normalization machinery, while slice and paged storage could share a stitching executor. This was real
  reuse, not merely moved pair-specific code.
- The same experiment also showed a steep complexity slope. Blocked layouts required virtual affine axes
  and fan-in storage; more exotic layouts would require still more structural machinery.
- Contiguous-run evidence is only one structural family. Affine sequences, repetition, wrapping, sparse or
  data-dependent positions, bit-level encodings, and dependent/ragged shapes need different structure.
- The short-run contract is slice-centric. It fits slice-like contiguous memory and paged memory, but not
  bitmap or encoded representations where elements do not exist as contiguous `T` objects.
- Correctness can degrade gracefully even when performance cannot. A novel storage/layout pair can use a
  slow generic baseline, while optimized execution should be deliberately implemented for combinations that
  matter.

## Scope lessons

- Automatic correctness composition is a reasonable goal. Automatic optimal performance composition across
  arbitrary layouts and storages is not a good near-term product goal.
- GPU support is not primarily a position-space iteration problem. It involves device memory, queues,
  kernels, synchronization, compilation, fusion, and operation scheduling. General CPU storage traits would
  not have solved the GPU problem.
- End users need simple, fast, safe APIs with no visible plans or evidence traits. Array machinery authors
  can accept bounded complexity, but should not need to understand a universal layout/storage algebra to
  implement one useful operation.
- The highest-value near-term target is a better ndarray for ordinary strided CPU arrays: clear ownership,
  better APIs, lazy producers, useful static shape information, and fast iteration.
- The experiments were valuable because they established constraints and performance mechanisms. They do
  not need to remain as public architecture in order to preserve those lessons.
