# =========================================================
#  Propagators/EMStepper.jl — Euler–Maruyama stepper
# =========================================================

"""
    EMStepper(dt)

Built-in Euler–Maruyama stepper.  Operates on raw vectors for speed;
wraps them in named views only when calling user drift!/diffusion!.

# Fields
- `dt::Float64` — nominal substep size (actual dt adjusted to divide dt_obs evenly)
"""
struct EMStepper <: AbstractStepper
    dt::Float64
end

allocate_workspace(::EMStepper, ::AbstractLatentModel) = nothing

"""
    propagate!(s::EMStepper, x, model, p, t, dt_obs, rng, ws)

Advance particle state `x` (a raw vector, typically `view(X,:,i)`)
from time `t` to `t + dt_obs` using Euler–Maruyama substeps.

`ws` is the `PFWorkspace` providing thread-local buffers and the cached layout.
"""
function propagate!(s::EMStepper, x::AbstractVector, model::AbstractLatentModel,
                    p, t::Float64, dt_obs::Float64, rng, ws)

    tid = Threads.threadid()

    # Raw buffers (thread-local)
    du_raw = ws.du_per_thread[tid]
    xi     = ws.xi_per_thread[tid]

    # Named views (no copy) wrapping raw buffers for user code
    layout = ws.layout
    u  = state_view(x, layout)
    du = state_view(du_raw, layout)

    nsub = compute_nsub(s.dt, dt_obs)
    dt   = dt_obs / nsub
    sqrt_dt = sqrt(dt)

    if noise_type(model) isa DiagonalNoise
        g_raw = ws.gdiag_per_thread[tid]
        g     = state_view(g_raw, layout)

        @inbounds for j in 1:nsub
            t_j = t + (j - 1) * dt

            drift!(du, model, u, p, t_j)
            diffusion!(g, model, u, p, t_j)

            randn!(rng, xi)     # xi has length d for diagonal noise
            for k in eachindex(x)
                x[k] += du_raw[k] * dt + g_raw[k] * xi[k] * sqrt_dt
            end
        end
    else  # CorrelatedNoise
        G         = ws.G_per_thread[tid]
        noise_tmp = ws.noise_temp_per_thread[tid]

        @inbounds for j in 1:nsub
            t_j = t + (j - 1) * dt

            drift!(du, model, u, p, t_j)
            diffusion!(G, model, u, p, t_j)

            randn!(rng, xi)     # xi has length m (noise_dim)
            mul!(noise_tmp, G, xi)

            for k in eachindex(x)
                x[k] += du_raw[k] * dt + noise_tmp[k] * sqrt_dt
            end
        end
    end

    return nothing
end

export EMStepper
