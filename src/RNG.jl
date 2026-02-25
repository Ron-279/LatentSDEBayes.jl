# =========================================================
#  RNG.jl — Centralized seed + deterministic substreams
# =========================================================

using Random: Xoshiro
using StableHashTraits: stable_hash

"""
    RNGConfig(seed::UInt64)

Single-seed configuration. All randomness in the package derives from this.
"""
struct RNGConfig
    seed::UInt64
end

RNGConfig(seed::Integer) = RNGConfig(UInt64(seed))

"""
    make_rng(cfg::RNGConfig) → Xoshiro

Create the master RNG from a user config.
"""
make_rng(cfg::RNGConfig) = Xoshiro(cfg.seed)

"""
    _hash_to_uint64(x) → UInt64

Deterministically hash an object to a UInt64 seed.
`stable_hash` returns a `Vector{UInt8}`; we reinterpret the first 8 bytes.
"""
function _hash_to_uint64(x)
    h = stable_hash(x; version=4)
    return reinterpret(UInt64, h[1:8])[1]
end

"""
    pf_rng(master_seed, iter, eval_id) → Xoshiro

Deterministically derive a PF-level RNG for a given MCMC iteration
and evaluation ID (0 = current, 1 = proposed, etc.).
"""
function pf_rng(master_seed::UInt64, iter::Int, eval_id::Int)
    return Xoshiro(_hash_to_uint64((master_seed, iter, eval_id)))
end

"""
    seed_thread_rngs!(rngs::Vector, pf_seed::UInt64)

Seed per-thread RNGs deterministically from the PF-level seed.
Must be called at the start of each `pf_loglik` evaluation.
"""
function seed_thread_rngs!(rngs::AbstractVector{<:Xoshiro}, pf_seed::UInt64)
    for j in eachindex(rngs)
        rngs[j] = Xoshiro(_hash_to_uint64((pf_seed, j)))
    end
end

export RNGConfig, make_rng, pf_rng, seed_thread_rngs!
