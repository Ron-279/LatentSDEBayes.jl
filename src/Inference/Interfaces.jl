# =========================================================
#  Interfaces.jl — Abstract types, traits, and required methods
# =========================================================

# ── Noise-structure traits ───────────────────────────────
abstract type AbstractNoiseType end
struct DiagonalNoise   <: AbstractNoiseType end
struct CorrelatedNoise <: AbstractNoiseType end

export DiagonalNoise, CorrelatedNoise

# ── Latent Model ─────────────────────────────────────────
"""
    AbstractLatentModel

Subtype this to define your SDE.  Required methods:

    state_template(model)         → ComponentArray
    drift!(du, model, u, p, t)    → nothing
    diffusion!(g, model, u, p, t) → nothing

Optional traits:

    noise_type(model)  → DiagonalNoise() | CorrelatedNoise()
    noise_dim(model)   → Int  (required for CorrelatedNoise)
"""
abstract type AbstractLatentModel end

function state_template(::AbstractLatentModel)
    error("Implement LatentSDEBayes.state_template(::YourModel) → ComponentArray")
end

@inline function drift!(du, model::AbstractLatentModel, u, p, t)
    error("Implement LatentSDEBayes.drift!(du, ::YourModel, u, p, t)")
end

@inline function diffusion!(g_or_G, model::AbstractLatentModel, u, p, t)
    error("Implement LatentSDEBayes.diffusion!(g_or_G, ::YourModel, u, p, t)")
end

# Traits
noise_type(::AbstractLatentModel) = DiagonalNoise()
noise_dim(::AbstractLatentModel)  = error("Implement noise_dim for CorrelatedNoise")

# Derived
@inline state_dim(m::AbstractLatentModel) = length(state_template(m))

export AbstractLatentModel, state_template, drift!, diffusion!
export noise_type, noise_dim, state_dim

# ── Observation Model ────────────────────────────────────
"""
    AbstractObsModel

Subtype this to define how latent states produce observations.  Required:

    loglik_step(obs, data_k, u_k, theta, obs_state) → (ll, obs_state_new)
    init_obs_state(obs, theta) → initial obs_state

Optional trait:

    obs_state_type(obs, ::Type{T}) → concrete type of obs_state
"""
abstract type AbstractObsModel end

@inline function loglik_step(obs::AbstractObsModel, data_k, u_k, theta, obs_state)
    error("Implement LatentSDEBayes.loglik_step(::$(typeof(obs)), ...)")
end

function init_obs_state(obs::AbstractObsModel, theta)
    error("Implement LatentSDEBayes.init_obs_state(::$(typeof(obs)), theta)")
end

"""
    obs_state_type(obs, theta) → Type

Returns the concrete type of the observation state.  Default: inferred from
`init_obs_state`.  Override for tighter type inference if needed.
"""
obs_state_type(obs::AbstractObsModel, theta) = typeof(init_obs_state(obs, theta))

export AbstractObsModel, loglik_step, init_obs_state, obs_state_type

# ── Stepper / Propagator ────────────────────────────────
"""
    AbstractStepper

Subtype this to define a time-stepping scheme.  Required:

    propagate!(stepper, x, model, theta, t, dt_obs, rng, workspace) → nothing
    allocate_workspace(stepper, model) → workspace
"""
abstract type AbstractStepper end

@inline function propagate!(stepper::AbstractStepper, x, model, theta, t, dt_obs, rng, workspace)
    error("Implement LatentSDEBayes.propagate!(::$(typeof(stepper)), ...)")
end

allocate_workspace(::AbstractStepper, ::AbstractLatentModel) = nothing

export AbstractStepper, propagate!, allocate_workspace
