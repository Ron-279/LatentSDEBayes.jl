# =========================================================
#  Inference/Chains.jl — MCMC chain storage
# =========================================================

"""
    MCMCChain

Stores PMMH output: parameter samples, log-likelihoods, acceptance.
"""
struct MCMCChain
    samples::Matrix{Float64}       # (n_free × n_stored)
    loglik::Vector{Float64}        # PF log-likelihood at each iteration
    log_posterior::Vector{Float64}  # log-posterior (prior + loglik + Jacobian)
    accepted::BitVector
    param_paths::Vector{FieldPath}
end

"""
    acceptance_rate(chain) → Float64
"""
acceptance_rate(chain::MCMCChain) = mean(chain.accepted)

export MCMCChain, acceptance_rate
