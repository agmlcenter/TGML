# Runtime and numerical fixes

## Implemented

- Fixed-ER and physical-ER marginals are computed once per distinct graph topology in the dataset adapter and cached on CPU.
- Cached directed gates are batched by PyG and reused by every message-passing layer and epoch.
- D-ST performs one learned structural factorization in layer 1 and reuses that gate in later layers.
- Components of equal size in a PyG batch share one batched Cholesky launch.
- If an FP32 learned Laplacian fails Cholesky because of an extreme conductance range, it is rebuilt and solved in FP64 without diagonal jitter.

## Correctness guards

- `test_cached_er_gates_equal_direct_computation` compares cached fixed ER with a fresh direct computation.
- `test_batched_cholesky_matches_individual_graphs` compares a block-diagonal batch with separate graph solves.
- The existing analytic gradient check remains enabled.

## Expected impact

The v2 implementation recomputed fixed ER inside every layer and batch, which made a parameter-free baseline unnecessarily slow. The v3 cache removes that repeated factorization. Learned A-ST cannot use this cache because conductances change with features, parameters, and layers. D-ST is the primary exact efficiency variant for learned conductances.
