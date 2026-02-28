# =========================================================
#  volcano_models.jl — Volcano Core-Annular Flow (CAF) model
#
#  Defines the latent SDE, observation model, and parameter structs
#  for use with LatentSDEBayes.jl.  Imported by all four notebooks.
# =========================================================

using LatentSDEBayes
using ComponentArrays
using Distributions

# ═════════════════════════════════════════════════════════
#  1. Parameter structs
# ═════════════════════════════════════════════════════════
#
#  Every parameter that might ever need a prior distribution
#  lives inside the struct hierarchy so FieldPath can address it.
#  Whether a parameter is free or fixed is decided at runtime
#  via ParameterSpec — not by struct layout.

Base.@kwdef struct VolcanoSDEParams{T}
    beta::T        = 1.2       # β — viscosity ratio
    M::T           = 10.0      # M — viscosity parameter
    gamma::T       = 69.0      # γ — relaxation strength
    kappa::T       = 0.57      # κ — coupling gain
    I_ext::T       = 0.025     # I — external forcing
    epsilon::T     = 4.3       # ε — time-scale separation (1/τ)
    m::T           = 34.5      # m — sigmoid steepness
    sigma_P::T     = 0.0027    # σ_P — fast-variable noise amplitude
    sigma_delta::T = 0.005     # σ_δ — slow-variable noise amplitude
end

Base.@kwdef struct VolcanoObsParams{T}
    lake_base::T    = 50.0     # H₀ — baseline lake level
    lake_scale::T   = 9.0      # Q_T → height gain
    lake_sigma::T   = 0.02     # height measurement noise σ_H

    degas_scale::T  = 690.0    # drop → signal gain α
    degas_decay::T  = 0.23     # memory leak λ
    degas_thresh::T = 1e-4     # deadband threshold θ
    degas_sigma::T  = 0.001    # degas measurement noise σ_D
    degas_nu::T     = 4.0      # Student-t degrees of freedom
end

Base.@kwdef struct VolcanoParams{T}
    sde::VolcanoSDEParams{T} = VolcanoSDEParams{T}()
    obs::VolcanoObsParams{T} = VolcanoObsParams{T}()
end

# ═════════════════════════════════════════════════════════
#  2. Numerically stable sigmoid
# ═════════════════════════════════════════════════════════

@inline function sigmoid(x::T) where {T<:Real}
    x ≥ zero(T) ? inv(one(T) + exp(-x)) : (ex = exp(x); ex / (one(T) + ex))
end

# ═════════════════════════════════════════════════════════
#  3. Flux mapping: (P, δ) → (Q₁, Q₂)
# ═════════════════════════════════════════════════════════

"""
    fluxes_scalar(P, δ, β, M) → (Q1, Q2)

Analytical core-annular flux from the CAF model.
Q1 = core flux, Q2 = annulus flux, QT = Q1 + Q2 = total flux.
"""
function fluxes_scalar(P::Real, δ::Real, β::Real, M::Real)
    δ² = δ^2
    δ⁴ = δ^4
    ln_δ = log(δ)

    # Q₁: Core Flow
    term_log_Q1  = 4 * (1 - β) * δ⁴ * ln_δ
    term_poly_Q1 = -2 * β * δ² + (2 * β - M) * δ⁴
    term_P_Q1    = P * (-2 * β * δ² + β * (2 - M) * δ⁴)
    Q1 = (π / (8 * β)) * (term_log_Q1 + term_poly_Q1 + term_P_Q1)

    # Q₂: Annulus Flow
    term_log_Q2  = 4 * (β - 1) * δ⁴ * ln_δ
    term_poly_Q2 = -(3 * β - 2) * δ⁴ + 2 * (2 * β - 1) * δ² - β
    term_P_Q2    = P * (-β * (δ² - 1)^2)
    Q2 = (π / (8 * β)) * (term_log_Q2 + term_poly_Q2 + term_P_Q2)

    return Q1, Q2
end

# Convenience: pass parameter struct → reads β and M from sde
fluxes_scalar(P::Real, δ::Real, p::VolcanoParams) = fluxes_scalar(P, δ, p.sde.beta, p.sde.M)

# ═════════════════════════════════════════════════════════
#  4. Latent SDE model (the CAF system)
# ═════════════════════════════════════════════════════════

struct VolcanoLatentModel <: LatentSDEBayes.AbstractLatentModel end

function LatentSDEBayes.state_template(::VolcanoLatentModel)
    return ComponentArray(P=0.0, delta=0.0)
end

LatentSDEBayes.noise_type(::VolcanoLatentModel) = DiagonalNoise()

"""
Drift: the deterministic part of the CAF SDE.

    dP/dt  = -2γ (P+1)(P+1/β)(2P+1+1/β) - κ(δ-0.5) + I       [fast]
    dδ/dt  = ε · δ(1-δ) · [σ(m(P-Pc)) - δ]                     [slow]

    with Pc = -(1/2)(1 + 1/β),  σ(x) = 1/(1+e^{-x})
"""
function LatentSDEBayes.drift!(du, ::VolcanoLatentModel, u, p, t)
    P = u.P
    δ = u.delta
    s = p.sde

    invβ = inv(s.beta)
    Pc   = -0.5 * (1.0 + invβ)

    # Cubic nullcline (exact form from the CAF model)
    cubic = (P + 1.0) * (P + invβ) * (2.0*P + 1.0 + invβ)

    # Fast equation: dP/dt
    du.P = -2.0 * s.gamma * cubic - s.kappa * (δ - 0.5) + s.I_ext

    # Sigmoid activation for slow variable
    sig = sigmoid(s.m * (P - Pc))

    # Slow equation: dδ/dt  (with δ(1-δ) factor)
    du.delta = s.epsilon * δ * (1.0 - δ) * (sig - δ)

    return nothing
end

"""
Diffusion: the stochastic forcing amplitudes.
Diagonal noise — each component has independent Wiener process.
"""
function LatentSDEBayes.diffusion!(g, ::VolcanoLatentModel, u, p, t)
    g.P     = p.sde.sigma_P
    g.delta = p.sde.sigma_delta * u.delta * (1.0 - u.delta)
    return nothing
end

# ═════════════════════════════════════════════════════════
#  5. Observation model (for Notebooks 2-4)
# ═════════════════════════════════════════════════════════

"""
Observation data at each time step: lake height + degassing signal.
"""
struct VolcanoObs{T}
    yH::T   # lake height measurement
    yD::T   # degassing rate measurement
end

"""
Per-particle observation memory: tracks the leaky-integrator degassing state.
"""
struct VolcanoObsState{T}
    s_prev::T        # leaky integrator of Q2-drops (degassing memory)
    q2_prev::T       # previous Q2 value (to detect drops)
end

struct VolcanoObsModel <: LatentSDEBayes.AbstractObsModel end

function LatentSDEBayes.init_obs_state(::VolcanoObsModel, theta)
    return VolcanoObsState(0.0, 0.0)
end

function LatentSDEBayes.loglik_step(
    ::VolcanoObsModel,
    data_k::VolcanoObs,
    u_k,
    theta,
    obs_state::VolcanoObsState,
)
    obs = theta.obs
    β = theta.sde.beta
    M = theta.sde.M

    # ── Map latent → fluxes ──────────────────────────────
    Q1, Q2 = fluxes_scalar(u_k.P, u_k.delta, β, M)
    QT = Q1 + Q2

    # ── Lake height channel ──────────────────────────────
    predicted_H = obs.lake_base + obs.lake_scale * QT
    z_H = (data_k.yH - predicted_H) / obs.lake_sigma
    ll_H = -0.5 * z_H^2 - log(obs.lake_sigma) - 0.5 * log(2π)

    # ── Degassing channel (stateful: leaky integrator) ───
    drop  = obs_state.q2_prev - Q2                     # positive = decrease in Q2
    β = 10.0  # larger β → closer to ReLU TODO: check what is a good value of this parameter!
    drive = (1/β) * log1p(exp(β * (drop - obs.degas_thresh)))
    s_new = obs_state.s_prev * (1.0 - obs.degas_decay) + drive * obs.degas_scale # deadband / noise gate

    # Degassing likelihood (Student-t for heavy tails)
    z_D = (data_k.yD - s_new) / obs.degas_sigma
    ν = obs.degas_nu
    ll_D = lgamma((ν + 1) / 2) - lgamma(ν / 2) -
           0.5 * log(ν * π) - log(obs.degas_sigma) -
           ((ν + 1) / 2) * log(1.0 + z_D^2 / ν)

    ll = ll_H + ll_D
    new_state = VolcanoObsState(s_new, Q2)

    return (ll, new_state)
end

# ═════════════════════════════════════════════════════════
#  6. Default ParameterSpec for inference
# ═════════════════════════════════════════════════════════
#
#  This is the "baseline" spec where β and M are fixed.
#  To make M free, just add it to the free list with a prior:
#
#    FieldPath(:sde, :M) => LogNormal(log(10.0), 0.3)
#

function default_volcano_spec()
    return ParameterSpec(
        free = [
            FieldPath(:sde, :gamma),
            FieldPath(:sde, :kappa),
            FieldPath(:sde, :sigma_P),
            FieldPath(:sde, :sigma_delta),
            FieldPath(:obs, :lake_scale),
            FieldPath(:obs, :lake_sigma),
        ],
        priors = [
            FieldPath(:sde, :gamma)        => Uniform(50.0, 90.0),
            FieldPath(:sde, :kappa)         => Normal(0.5, 0.2),
            FieldPath(:sde, :sigma_P)       => LogNormal(log(2.7e-3), 0.5),
            FieldPath(:sde, :sigma_delta)   => LogNormal(log(5e-3), 0.5),
            FieldPath(:obs, :lake_scale)    => Normal(9.0, 2.0),
            FieldPath(:obs, :lake_sigma)    => LogNormal(log(0.02), 0.5),
        ],
        transforms = [
            FieldPath(:sde, :sigma_P)     => LogTransform(),
            FieldPath(:sde, :sigma_delta) => LogTransform(),
            FieldPath(:obs, :lake_sigma)  => LogTransform(),
        ],
    )
end
