# =========================================================
#  Inference/PMMH.jl — Particle Marginal Metropolis–Hastings
#
#  The MCMC inner loop uses CompiledSpec for:
#    • pack/unpack with zero Dict lookups
#    • log_prior with typed tuple priors
#    • named chain output via cspec.names
# =========================================================

"""
    pmmh(rng, model, obs, stepper, data, theta0, cspec, pf_cfg, mcmc_cfg;
         obs_times=nothing, verbose=true, print_every=100) → MCMCChain

Run PMMH.  All parameter handling goes through `cspec::CompiledSpec`.

# Arguments
- `theta0`  — initial parameter struct (e.g. `VolcanoParams{Float64}()`)
- `cspec`   — compiled spec from `compile(spec, theta0)`
- `pf_cfg`  — `PFConfig(N=..., ...)`
- `mcmc_cfg`— `MCMCConfig(n_iter=..., ...)`

# Returns
`MCMCChain` with named parameter traces accessible by `:sde_gamma` etc.
"""
function pmmh(
    rng,
    model::AbstractLatentModel,
    obs::AbstractObsModel,
    stepper::AbstractStepper,
    data,
    theta0,
    cspec::CompiledSpec,
    pf_cfg::PFConfig,
    mcmc_cfg::MCMCConfig;
    obs_times = nothing,
    u0 = state_template(model),
    verbose::Bool = true,
    print_every::Int = 100,
)
    n_iter  = mcmc_cfg.n_iter
    burn_in = mcmc_cfg.burn_in
    thin    = mcmc_cfg.thin
    n_free  = cspec.n_free

    # ── Initialize ───────────────────────────────────────
    φ_current = pack(theta0, cspec)
    theta_current = theta0

    # Preallocate workspace (once, reused every iteration)
    ws = allocate_pf_workspace(model, obs, stepper, theta_current, u0, pf_cfg)

    ll_current = pf_loglik(rng, model, obs, stepper, data, theta_current, u0, pf_cfg;
                           obs_times=obs_times, workspace=ws)
    lp_current = log_prior(theta_current, cspec)
    logJ_current = 0.0  # theta0 is already constrained

    # ── Storage ──────────────────────────────────────────
    n_stored = max(1, div(n_iter - burn_in, thin))
    samples       = zeros(Float64, n_stored, n_free)
    theta_samples = zeros(Float64, n_stored, n_free)
    loglik_trace  = zeros(Float64, n_stored)
    logpost_trace = zeros(Float64, n_stored)
    accepted_vec  = falses(n_stored)

    store_idx = 0
    n_accepted = 0

    # ── MCMC loop ────────────────────────────────────────
    for iter in 1:n_iter
        # (1) Propose
        φ_proposed = propose(rng, φ_current, mcmc_cfg)

        # (2) Unpack (fast: @generated, no Dict)
        theta_proposed, logJ_proposed = unpack(φ_proposed, cspec)

        # (3) Prior (fast: typed tuple)
        lp_proposed = log_prior(theta_proposed, cspec)

        if lp_proposed == -Inf
            # Reject immediately
            if iter > burn_in && (iter - burn_in) % thin == 0
                store_idx += 1
                samples[store_idx, :]       .= φ_current
                _store_constrained!(theta_samples, store_idx, theta_current, cspec)
                loglik_trace[store_idx]  = ll_current
                logpost_trace[store_idx] = ll_current + lp_current + logJ_current
            end
            continue
        end

        # (4) Particle filter likelihood estimate
        ll_proposed = pf_loglik(rng, model, obs, stepper, data, theta_proposed, u0, pf_cfg;
                                obs_times=obs_times, workspace=ws)

        # (5) MH acceptance ratio (includes Jacobian correction)
        log_alpha = (ll_proposed + lp_proposed + logJ_proposed) -
                    (ll_current + lp_current + logJ_current)

        if log(rand(rng)) < log_alpha
            φ_current     = φ_proposed
            theta_current = theta_proposed
            ll_current    = ll_proposed
            lp_current    = lp_proposed
            logJ_current  = logJ_proposed
            n_accepted += 1
        end

        # (6) Store
        if iter > burn_in && (iter - burn_in) % thin == 0
            store_idx += 1
            samples[store_idx, :]       .= φ_current
            _store_constrained!(theta_samples, store_idx, theta_current, cspec)
            loglik_trace[store_idx]  = ll_current
            logpost_trace[store_idx] = ll_current + lp_current + logJ_current
            accepted_vec[store_idx]  = (φ_current === φ_proposed)
        end

        # (7) Print
        if verbose && iter % print_every == 0
            ar = round(n_accepted / iter * 100, digits=1)
            println("PMMH iter $iter/$n_iter  ll=$(round(ll_current, sigdigits=5))  " *
                    "accept=$(ar)%")
        end
    end

    # Trim if needed
    actual = min(store_idx, n_stored)

    return MCMCChain(
        samples[1:actual, :],
        theta_samples[1:actual, :],
        loglik_trace[1:actual],
        logpost_trace[1:actual],
        accepted_vec[1:actual],
        copy(cspec.names),
    )
end

"""Store constrained values for the i-th sample row."""
@generated function _store_constrained!(mat, idx, theta, cspec::CompiledSpec{VP}) where {VP}
    N = length(VP.parameters)
    exprs = [:(mat[idx, $i] = _getpath(theta, cspec.val_paths[$i])) for i in 1:N]
    return Expr(:block, exprs..., :nothing)
end

export pmmh
