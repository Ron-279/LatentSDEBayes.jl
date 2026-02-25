# =========================================================
#  ParticleFilter/Resampling.jl — Resampling schemes
# =========================================================

"""
    systematic_resample!(rng, ws, X, aux)

Systematic resampling.  Resamples columns of `X` and entries of `aux`
in-place using the normalized weights in `ws.w`.
"""
function systematic_resample!(rng, ws::PFWorkspace, X::Matrix, aux::Vector)
    N = size(X, 2)

    # Build CDF
    ws.cdf[1] = ws.w[1]
    @inbounds for i in 2:N
        ws.cdf[i] = ws.cdf[i-1] + ws.w[i]
    end
    ws.cdf[N] = 1.0  # clamp

    # Single uniform draw
    u0 = rand(rng) / N
    j = 1

    @inbounds for i in 1:N
        u_i = u0 + (i - 1) / N
        while ws.cdf[j] < u_i && j < N
            j += 1
        end
        ws.ancestors[i] = j
    end

    # Copy selected particles into scratch
    d = size(X, 1)
    @inbounds for i in 1:N
        a = ws.ancestors[i]
        for k in 1:d
            ws.X_tmp[k, i] = X[k, a]
        end
        ws.aux_tmp[i] = aux[a]
    end

    # Copy back
    copyto!(X, ws.X_tmp)
    copyto!(aux, ws.aux_tmp)

    # Reset weights to uniform
    ws.logw .= -log(N)
    ws.w    .= 1.0 / N

    return nothing
end

export systematic_resample!
