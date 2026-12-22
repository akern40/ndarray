# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.0](https://github.com/akern40/ndarray/releases/tag/nd-bits-v0.0.0) - 2026-12-22

### Added

- *(nd-core)* implement nd-iter for immutable arrays and remove legacy Map/UnordTraversal
- [**breaking**] require explicit iteration order throughout
- *(nd-core)* [**breaking**] add ArrayRef, ArrayView, ArrayViewMut, and Array
- *(nd-bits)* add generic BitSlice and NonNull BitCursor crate ([#18](https://github.com/akern40/ndarray/pull/18))

### Other

- apply std must_use policy
- *(nd-core)* skip O(N) dense validation and add ndarray baselines
- *(nd-storage)* [**breaking**] make Cursor lifetime-free with Item<'a> GAT
