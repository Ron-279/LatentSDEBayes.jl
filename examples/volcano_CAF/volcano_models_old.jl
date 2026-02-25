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

Base.@kwdef struct VolcanoSDEParams{T}
    beta::T        = 1.2       # viscosity ratio
    gamma::T       = 69.0      # relaxation strength
    kappa::T       = 0.57      # coupling gain
    I_ext::T       = 0.025     # external forcing
    epsilon::T     = 4.3       # time-scale separation (1/τ)
    m::T           = 34.5      # sigmoid steepness
    sigma_P::T     = 0.0027    # fast-variable noise amplitude
    sigma_delta::T = 0.005     # slow-variable noise amplitude
end

Base.@kwdef struct VolcanoObsParams{T}
    lake_base::T    = 50.0     # baseline lake level H₀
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
    M::T = 10.0               # viscosity parameter (fixed constant)
end

# ═════════════════════════════════════════════════════════
#  2. Latent SDE model (the CAF system)
# ═════════════════════════════════════════════════════════

struct VolcanoLatentModel <: LatentSDEBayes.AbstractLatentModel end

function LatentSDEBayes.state_template(::VolcanoLatentModel)
    return ComponentArray(P=0.0, delta=0.0)
end

LatentSDEBayes.noise_type(::VolcanoLatentModel) = DiagonalNoise()

"""
Drift: the deterministic part of the CAF SDE.

State variables:
  - P: dimensionless pressure (fast variable)
  - δ: annulus thickness fraction (slow variable, ∈ [0,1])

The system exhibits excitable dynamics: P can spike when δ crosses
a threshold, mimicking gas pistoning / lava lake oscillations.
"""
function LatentSDEBayes.drift!(du, ::VolcanoLatentModel, u, p, t)
    # Unpack (named access via ComponentArray views)
    P = u.P
    δ = u.delta
    s = p.sde

    # Viscosity function μ(δ) — smooth interpolation
    μ = 1.0 + (p.M - 1.0) * δ^s.beta

    # Cubic nullcline for P
    cubic = P^3 - P

    # Sigmoid activation for slow variable
    sig = 1.0 / (1.0 + exp(-s.m * (P - 0.0)))

    # Fast equation: dP/dt
    du.P = -2.0 * s.gamma * cubic / μ - s.kappa * (δ - 0.5) + s.I_ext

    # Slow equation: dδ/dt  (ε controls time-scale separation)
    du.delta = s.epsilon * (sig - δ)

    return nothing
end

"""
Diffusion: the stochastic forcing amplitudes.
Diagonal noise — each component has independent Wiener process.
"""
function LatentSDEBayes.diffusion!(g, ::VolcanoLatentModel, u, p, t)
    g.P     = p.sde.sigma_P
    # State-dependent noise for δ: peaks at δ=0.5, vanishes at boundaries
    g.delta = p.sde.sigma_delta * u.delta * (1.0 - u.delta)
    return nothing
end

# ═════════════════════════════════════════════════════════
#  3. Observation model (for Notebooks 2-4)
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
    s_prev::T        # leaky integrator of δ-drops (degassing memory)
    delta_prev::T    # previous δ value (to detect drops)
end

struct VolcanoObsModel <: LatentSDEBayes.AbstractObsModel end

function LatentSDEBayes.init_obs_state(::VolcanoObsModel, theta)
    return VolcanoObsState(0.0, 0.5)
end

"""
    fluxes_scalar(u, p) → Q_T

Map latent state to observable "total flux" that drives lake height.
This is the forward observation function h(u, p).
"""
function fluxes_scalar(u, p)
    # Simple mapping: flux is a function of pressure and annulus thickness
    Q_T = u.P + 0.5  # shift so equilibrium ≈ 0.5
    return Q_T
end

function LatentSDEBayes.loglik_step(
    ::VolcanoObsModel,
    data_k::VolcanoObs,
    u_k,
    theta,
    obs_state::VolcanoObsState,
)
    obs = theta.obs

    # ── Lake height channel ──────────────────────────────
    Q_T = fluxes_scalar(u_k, theta)
    predicted_H = obs.lake_base + obs.lake_scale * Q_T
    z_H = (data_k.yH - predicted_H) / obs.lake_sigma
    ll_H = -0.5 * z_H^2 - log(obs.lake_sigma) - 0.5 * log(2π)

    # ── Degassing channel (stateful: leaky integrator) ───
    # Detect drops in δ
    Δδ = obs_state.delta_prev - u_k.delta
    drop = max(Δδ - obs.degas_thresh, 0.0)

    # Update leaky integrator
    s_new = obs.degas_decay * obs_state.s_prev + obs.degas_scale * drop

    # Degassing likelihood (Student-t for heavy tails)
    z_D = (data_k.yD - s_new) / obs.degas_sigma
    ν = obs.degas_nu
    ll_D = lgamma((ν + 1) / 2) - lgamma(ν / 2) -
           0.5 * log(ν * π) - log(obs.degas_sigma) -
           ((ν + 1) / 2) * log(1.0 + z_D^2 / ν)

    # Combined log-likelihood
    ll = ll_H + ll_D

    # Updated observation state
    new_state = VolcanoObsState(s_new, u_k.delta)

    return (ll, new_state)
end

# ═════════════════════════════════════════════════════════
#  4. Default ParameterSpec for inference
# ═════════════════════════════════════════════════════════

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
