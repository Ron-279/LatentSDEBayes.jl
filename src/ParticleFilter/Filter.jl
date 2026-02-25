# =========================================================
#  ParticleFilter/Filter.jl — Main bootstrap particle filter
# =========================================================

"""
    pf_loglik(rng, model, obs, stepper, data, theta, u0, pf_cfg;
              obs_times=nothing, workspace=nothing) → Float64

Estimate the log marginal likelihood log p(y₁:K | θ) using a
bootstrap particle filter.

# Arguments
- `rng` — RNG for this PF evaluation (use `pf_rng(...)` for PMMH)
- `model` — `AbstractLatentModel` defining the SDE
- `obs` — `AbstractObsModel` defining the observation likelihood
- `stepper` — `AbstractStepper` (e.g., `EMStepper(dt=0.01)`)
- `data` — indexable collection of observations, `data[k]` at time `obs_times[k]`
- `theta` — parameter struct (e.g., `VolcanoParams(...)`)
- `u0` — `ComponentArray` initial state
- `pf_cfg` — `PFConfig`

# Keyword Arguments
- `obs_times` — vector of observation times (default: `1.0:length(data)`)
- `workspace` — preallocated `PFWorkspace` (allocated if `nothing`)

# Returns
- `logZ::Float64` — estimated log marginal likelihood
"""
function pf_loglik(
    rng,
    model::AbstractLatentModel,
    obs::AbstractObsModel,
    stepper::AbstractStepper,
    data,
    theta,
    u0::ComponentArray,
    pf_cfg::PFConfig;
    obs_times = nothing,
    workspace = nothing,
)
    K = length(data)
    N = pf_cfg.N
    d = state_dim(model)

    # Default observation times: 1.0, 2.0, ...
    if obs_times === nothing
        obs_times = collect(1.0:K)
    end

    # Allocate workspace if not provided
    ws = workspace !== nothing ? workspace :
         allocate_pf_workspace(model, obs, stepper, theta, u0, pf_cfg)

    # Seed per-thread RNGs from this evaluation's RNG
    pf_seed = rand(rng, UInt64)
    seed_thread_rngs!(ws.rng_per_thread, pf_seed)

    # ── Initialize particles ─────────────────────────────
    X   = zeros(Float64, d, N)
    aux = Vector{typeof(init_obs_state(obs, theta))}(undef, N)

    u0_vec = collect(Float64, u0)   # plain vector
    obs0   = init_obs_state(obs, theta)

    for i in 1:N
        X[:, i] .= u0_vec
        aux[i]   = obs0
    end

    # Uniform initial weights
    ws.logw .= -log(N)

    # ── Run filter ───────────────────────────────────────
    logZ = 0.0
    t_prev = 0.0   # assume initial time = 0

    for k in 1:K
        t_k    = obs_times[k]
        dt_obs = t_k - t_prev

        # (a) Propagate each particle
        if pf_cfg.threaded
            Threads.@threads :static for i in 1:N
                tid = Threads.threadid()
                propagate!(stepper, view(X, :, i), model, theta, t_prev, dt_obs,
                           ws.rng_per_thread[tid], ws)
            end
        else
            thread_rng = ws.rng_per_thread[1]
            for i in 1:N
                propagate!(stepper, view(X, :, i), model, theta, t_prev, dt_obs,
                           thread_rng, ws)
            end
        end

        # (b) Weight: compute log-likelihood increment
        for i in 1:N
            u_named = state_view(view(X, :, i), ws.layout)
            ll, new_aux = loglik_step(obs, data[k], u_named, theta, aux[i])
            ws.logw[i] += ll
            aux[i] = new_aux
        end

        # (c) Normalize and accumulate evidence
        logZ += normalize_logweights!(ws)

        # (d) Resample if ESS too low
        ess = compute_ess(ws)
        if ess < pf_cfg.ess_frac * N
            systematic_resample!(rng, ws, X, aux)
        end

        t_prev = t_k
    end

    return logZ
end

export pf_loglik
