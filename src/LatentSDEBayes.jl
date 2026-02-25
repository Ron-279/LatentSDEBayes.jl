module LatentSDEBayes

using Random
using LinearAlgebra
using ComponentArrays
using Distributions
using LogExpFunctions
using StableHashTraits

# Re-export lgamma so notebooks/user code can use it without extra imports
using SpecialFunctions: lgamma
export lgamma

# ── Core abstractions and traits ──────────────────────────
include("Interfaces.jl")

# ── Named-view bridge (StateLayout + state_view) ─────────
include("StateViews.jl")

# ── Centralized RNG handling ─────────────────────────────
include("RNG.jl")

# ── Parameter pack/unpack + transforms ───────────────────
include("Parameters.jl")

# ── Propagators (steppers) ───────────────────────────────
include("Propagators/Propagators.jl")

# ── Particle Filter ──────────────────────────────────────
include("ParticleFilter/ParticleFilter.jl")

# ── Forward simulation (non-PF) ──────────────────────────
include("Simulation.jl")

# ── Inference (PMMH) ─────────────────────────────────────
include("Inference/Inference.jl")

end # module
