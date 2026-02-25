# =========================================================
#  ParticleFilter/Types.jl — Core PF data structures
# =========================================================

using Random: Xoshiro

# ── Configuration ────────────────────────────────────────

"""
    PFConfig(; N=1000, ess_frac=0.5, resampling=:systematic, threaded=false)
"""
Base.@kwdef struct PFConfig
    N::Int              = 1000
    ess_frac::Float64   = 0.5
    resampling::Symbol  = :systematic
    threaded::Bool      = false
end

export PFConfig

# ── Particle storage ─────────────────────────────────────

"""
    ParticleState{T, A}

- `u::Matrix{T}` — (state_dim × N), one particle per column
- `aux::Vector{A}` — per-particle observation state (concrete type)
"""
struct ParticleState{T, A}
    u::Matrix{T}
    aux::Vector{A}
end

export ParticleState

# ── Workspace (fully typed, no Any) ──────────────────────

"""
    PFWorkspace{T, A, L, SW}

Preallocated buffers for the particle filter.  All type parameters are concrete:

- `T` — element type (Float64, Float32, ...)
- `A` — observation state type (e.g., VolcanoObsState{Float64})
- `L` — StateLayout type
- `SW` — stepper workspace type (e.g., Nothing for EMStepper)
"""
struct PFWorkspace{T, A, L, SW}
    # Weight arrays
    logw::Vector{T}
    w::Vector{T}
    cdf::Vector{T}
    ancestors::Vector{Int}

    # Scratch for resampling
    X_tmp::Matrix{T}
    aux_tmp::Vector{A}

    # Cached layout for state_view
    layout::L

    # Per-thread buffers (indexed by threadid)
    du_per_thread::Vector{Vector{T}}
    G_per_thread::Vector{Matrix{T}}            # CorrelatedNoise
    gdiag_per_thread::Vector{Vector{T}}        # DiagonalNoise
    xi_per_thread::Vector{Vector{T}}           # noise innovations
    noise_temp_per_thread::Vector{Vector{T}}   # G * xi
    rng_per_thread::Vector{Xoshiro}
    stepper_workspace::Vector{SW}              # concrete type, NOT Any
end

export PFWorkspace

"""
    allocate_pf_workspace(model, obs, stepper, theta, u0, pf_cfg) → PFWorkspace

Preallocate all buffers.  Element type `T` is inferred from `u0`.
"""
function allocate_pf_workspace(
    model::AbstractLatentModel,
    obs::AbstractObsModel,
    stepper::AbstractStepper,
    theta,
    u0::ComponentArray,
    pf_cfg::PFConfig,
)
    T = eltype(u0)
    d = state_dim(model)
    N = pf_cfg.N
    nt = pf_cfg.threaded ? Threads.nthreads() : 1

    # Concrete observation state type
    A = obs_state_type(obs, theta)

    # Layout for named views
    layout = state_layout(state_template(model))

    # Noise dimension
    m = noise_type(model) isa DiagonalNoise ? d : noise_dim(model)

    # Stepper workspace (concrete type: Nothing for EMStepper, or whatever the user returns)
    sw_sample = allocate_workspace(stepper, model)
    SW = typeof(sw_sample)

    return PFWorkspace{T, A, typeof(layout), SW}(
        # Weights
        zeros(T, N), zeros(T, N), zeros(T, N), zeros(Int, N),

        # Resampling scratch
        zeros(T, d, N), Vector{A}(undef, N),

        # Layout
        layout,

        # Per-thread buffers
        [zeros(T, d) for _ in 1:nt],           # du
        [zeros(T, d, m) for _ in 1:nt],        # G
        [zeros(T, d) for _ in 1:nt],           # gdiag
        [zeros(T, m) for _ in 1:nt],           # xi
        [zeros(T, d) for _ in 1:nt],           # noise_tmp
        [Xoshiro(0) for _ in 1:nt],            # RNGs
        [allocate_workspace(stepper, model) for _ in 1:nt]::Vector{SW},
    )
end

export allocate_pf_workspace
