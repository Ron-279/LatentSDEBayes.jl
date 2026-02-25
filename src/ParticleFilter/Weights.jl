# =========================================================
#  ParticleFilter/Weights.jl — Log-weight arithmetic
# =========================================================

using LogExpFunctions: logsumexp

"""
    normalize_logweights!(ws) → log_evidence_increment

Normalize log-weights in-place.  Returns log(Z_k) for accumulation.
"""
function normalize_logweights!(ws::PFWorkspace)
    N = length(ws.logw)
    lse = logsumexp(ws.logw)
    log_Zk = lse - log(N)
    ws.logw .-= lse           # now sum(exp(logw)) ≈ 1
    return log_Zk
end

"""
    compute_ess(ws) → Float64

Effective sample size from normalized weights.
"""
function compute_ess(ws::PFWorkspace)
    ws.w .= exp.(ws.logw)
    return 1.0 / sum(abs2, ws.w)
end

export normalize_logweights!, compute_ess
