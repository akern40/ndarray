# Agent design notes

These files are temporary, non-authoritative working notes for agents on the `next` rewrite branch.
They are not user documentation and do not belong to the Starlight documentation set. The authoritative
source of truth is the code, tests, benchmarks, and human-written documentation.

Use progressive disclosure. Do not read every file by default.

1. Start with `design-overview.md` for the current architecture and active constraints.
2. Read only the topic file relevant to the task.
3. Consult `ndarray-iteration-survey.md` when designing traversal, producer, or parallel APIs.
4. Consult `benchmarks.md` before interpreting or changing traversal performance.
5. If current notes conflict with the code, trust the code and update the notes.

| file | read when |
|---|---|
| `design-overview.md` | starting any design or implementation task |
| `layout.md` | changing ranks, shapes, index spaces, layouts, or axis transformations |
| `layout-safety.md` | writing `unsafe`, or changing `Layout`, `InBounds`, or any transformation or plan trait |
| `rank-changing-layouts.md` | designing or implementing rank-changing layout transforms, fixed-rank caps, or rank-0 boundaries |
| `feature-flags.md` | adding Cargo features, crate boundaries, or `no_std`/`alloc` gating |
| `storage-composition.md` | changing storage traits, positions, access, validation, or `ArrayBase` composition |
| `iteration-plans.md` | changing element traversal, traversal plans, producers, or iteration semantics |
| `ndarray-iteration-survey.md` | comparing against upstream ndarray's iteration surface |
| `benchmarks.md` | benchmark methodology, current measurements, and performance conclusions |
| `ratchet.md` | before changing a file: which files are reviewed and settled |
| `pivot-lessons.md` | lessons from the abandoned arbitrary-storage composition direction |

The old chronological design log was intentionally removed from the active notes. Git history preserves
it if archaeology is needed; do not copy chronology back into these files. Record current conclusions,
open questions, and superseded designs only where the supersession explains a current constraint.
