# =========================================================
#  Inference/Proposals.jl — Proposal distributions for PMMH
# =========================================================

"""
    MCMCConfig(; n_iter, burn_in, thin, proposal_cov, adapt_interval)

Configuration for the PMMH sampler.
"""
Base.@kwdef struct MCMCConfig
    n_iter::Int         = 10_000
    burn_in::Int        = 1_000
    thin::Int           = 1
    proposal_cov::Union{Matrix{Float64}, Nothing} = nothing
    adapt_interval::Int = 0   # 0 = no adaptation
end

export MCMCConfig

"""
    propose(rng, phi_current, cfg::MCMCConfig) → phi_proposed

Random-walk Metropolis proposal in unconstrained space.
"""
function propose(rng, phi_current::Vector{Float64}, cfg::MCMCConfig)
    n = length(phi_current)
    if cfg.proposal_cov !== nothing
        # Multivariate normal with given covariance
        L = cholesky(cfg.proposal_cov).L
        return phi_current .+ L * randn(rng, n)
    else
        # Default: independent N(0, 0.01) perturbations
        return phi_current .+ 0.1 .* randn(rng, n)
    end
end

export propose
