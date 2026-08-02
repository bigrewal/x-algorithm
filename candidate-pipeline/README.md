**Step-by-Step Overview of the `candidate-pipeline` Crate**

This crate provides the core orchestration and building blocks for candidate retrieval pipelines in the x-algorithm recommendation system. It coordinates a sequence of stages that fetch, enrich, filter, score, and select candidates while providing observability (tracing + stats) and safety checks (e.g., length validation).

Here is a clear, newcomer-friendly walkthrough based strictly on the module and trait definitions:

1. **Entry Point & Overall Coordination** (`candidate_pipeline.rs` + `lib.rs`)
   - `lib.rs` is the library root. It publicly exposes the eight core modules so other code can import the pipeline components.
   - `candidate_pipeline.rs` defines the central `CandidatePipeline` trait. This trait declares the full contract for a pipeline: which query hydrators, sources, hydrators, filters, scorers, selectors, post-selection hydrators/filters, and side-effects to run, plus the final result size and any finalization logic.
   - The trait also provides the `execute` method (and supporting helpers such as `hydrate_query`, `fetch_candidates`, `hydrate`, `filter`, `score`, `select`, `run_side_effects`, etc.) that orchestrates the entire end-to-end flow. All other modules plug into this orchestration.

2. **Query Enrichment** (`query_hydrator.rs`)
   - Before fetching candidates, the pipeline can enrich the incoming `PipelineQuery` itself.
   - The `QueryHydrator<Q>` trait supplies an `enable` gate, a `run` wrapper (instrumented for tracing/stats), a `hydrate` method that performs the actual async work, and an `update` method that copies only the fields the hydrator is responsible for back into the query.
   - Errors are logged via tracing.

3. **Initial Candidate Fetching** (`source.rs`)
   - The `Source<Q, C>` trait is responsible for retrieving the initial set of `PipelineCandidate`s from query-dependent data sources.
   - It provides an `enable` gate, an instrumented `run` wrapper, and the core `source` async method. Logging occurs on success/failure.

4. **Candidate Enrichment / Hydration** (`hydrator.rs`)
   - Once candidates exist, they are enriched in parallel.
   - The `Hydrator` trait defines `enable`, `hydrate`, `run` (with length checks and tracing), `update`, and `update_all`.
   - A `CachedHydrator` sub-trait adds cache-backed behavior (`CacheStore`, `cache_key`/`cache_value`, `hydrate_from_cache` vs. `hydrate_from_client`, cache statistics). A blanket implementation automatically wires caching for any type that implements `CachedHydrator`.

5. **Filtering** (`filter.rs`)
   - Candidates are partitioned into “kept” and “removed” sets.
   - The `Filter` trait supplies `enable`, an instrumented `run` method, the core `filter` logic, a `name` helper (via `util::short_type_name`), and metrics emission (kept/removed counts via `global_stats_receiver`).

6. **Scoring** (`scorer.rs`)
   - Each kept candidate receives one or more scores.
   - The `Scorer<Q, C>` trait provides `enable`, an instrumented `run` wrapper, the `score` method, `update` (to copy scorer-owned fields), and `update_all` (which zips successful results back onto candidates). Output length is validated against the input candidate count.

7. **Selection / Truncation** (`selector.rs`)
   - The `Selector<Q, C>` trait decides the final set of candidates.
   - It defines `SelectResult<C>` (containing `selected` and `non_selected` vectors), plus `enable`, `run`, `select`, `score`, `sort`, and `size` methods. Instrumentation and stats are applied automatically.

8. **Post-Selection Stages** (declared in `candidate_pipeline.rs`)
   - After selection, the pipeline can run additional `post_selection_hydrators` and `post_selection_filters` on the chosen candidates.
   - These follow the same `Hydrator`/`Filter` contracts as earlier stages.

9. **Side Effects & Finalization** (`side_effect.rs` + `candidate_pipeline.rs`)
   - `SideEffect<Q, C>` allows arbitrary actions (e.g., logging, metrics, external notifications) to run after selection without changing the returned result.
   - It receives a `SideEffectInput` containing the query plus the selected/non-selected candidate lists. The trait supplies `enable`, an instrumented `run`, the `side_effect` method, and naming.
   - Finally, `result_size` and `finalize` (from the main pipeline trait) control how many candidates are returned and perform any last cleanup.

**Key Design Patterns Visible Across All Modules**
- Every stage trait has an `enable` method to gate execution.
- Most `run` methods are annotated with `xai_stats_macro::receive_stats` and `tracing::instrument` for observability.
- Naming is consistently derived via `util::short_type_name`.
- All components are bounded by `PipelineQuery` and/or `PipelineCandidate` traits.
- The architecture is deliberately modular: each concern (source, hydrate, filter, score, select, side-effect) lives in its own file and can be composed via the central `CandidatePipeline` trait.

This produces a safe, observable, cache-aware, and extensible pipeline that moves a query through fetch → enrich → filter → score → select → post-process → side-effects.
