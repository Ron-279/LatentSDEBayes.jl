# =========================================================
#  Simulation.jl — Forward SDE simulation (single trajectory)
# =========================================================
#
#  Used for generating synthetic data, visualization, and validation.
#  NOT the particle filter — this propagates one trajectory and records it.
#
# =========================================================

"""
    SimulationResult{T}

Result of a forward simulation.

- `t::Vector{Float64}` — time grid
- `u::Matrix{T}` — (state_dim × n_times) state trajectory
"""
struct SimulationResult{T}
    t::Vector{Float64}
    u::Matrix{T}
end

export SimulationResult

"""
    simulate(rng, model, theta, u0, tspan, dt; save_dt=dt) → SimulationResult

Simulate a single SDE trajectory using Euler–Maruyama.

# Arguments
- `rng` — RNG
- `model` — `AbstractLatentModel`
- `theta` — parameter struct
- `u0` — `ComponentArray` initial state
- `tspan` — `(t0, tf)` simulation interval
- `dt` — integration step size

# Keyword Arguments
- `save_dt` — interval at which to save states (default: every step)
"""
function simulate(
    rng,
    model::AbstractLatentModel,
    theta,
    u0::ComponentArray,
    tspan::Tuple{Float64, Float64},
    dt::Float64;
    save_dt::Float64 = dt,
)
    t0, tf = tspan
    d = state_dim(model)
    layout = state_layout(state_template(model))

    # Current state (mutable copy)
    x = collect(Float64, u0)

    # Preallocate buffers
    du_raw = zeros(d)
    m_noise = noise_type(model) isa DiagonalNoise ? d : noise_dim(model)
    xi = zeros(m_noise)

    # Output storage
    save_step = max(1, round(Int, save_dt / dt))
    n_steps = round(Int, (tf - t0) / dt)
    n_saves = div(n_steps, save_step) + 1

    t_out = zeros(n_saves)
    u_out = zeros(d, n_saves)

    t_out[1] = t0
    u_out[:, 1] .= x

    save_idx = 1
    sqrt_dt = sqrt(dt)

    if noise_type(model) isa DiagonalNoise
        g_raw = zeros(d)
        u_view = state_view(x, layout)
        du_view = state_view(du_raw, layout)
        g_view = state_view(g_raw, layout)

        for step in 1:n_steps
            t_j = t0 + (step - 1) * dt

            drift!(du_view, model, u_view, theta, t_j)
            diffusion!(g_view, model, u_view, theta, t_j)

            randn!(rng, xi)
            @inbounds for k in 1:d
                x[k] += du_raw[k] * dt + g_raw[k] * xi[k] * sqrt_dt
            end

            if step % save_step == 0
                save_idx += 1
                t_out[save_idx] = t0 + step * dt
                u_out[:, save_idx] .= x
            end
        end
    else  # CorrelatedNoise
        G = zeros(d, m_noise)
        noise_tmp = zeros(d)
        u_view = state_view(x, layout)
        du_view = state_view(du_raw, layout)

        for step in 1:n_steps
            t_j = t0 + (step - 1) * dt

            drift!(du_view, model, u_view, theta, t_j)
            diffusion!(G, model, u_view, theta, t_j)

            randn!(rng, xi)
            mul!(noise_tmp, G, xi)

            @inbounds for k in 1:d
                x[k] += du_raw[k] * dt + noise_tmp[k] * sqrt_dt
            end

            if step % save_step == 0
                save_idx += 1
                t_out[save_idx] = t0 + step * dt
                u_out[:, save_idx] .= x
            end
        end
    end

    # Trim if needed (rounding can leave trailing zeros)
    return SimulationResult(t_out[1:save_idx], u_out[:, 1:save_idx])
end

"""
    get_component(result::SimulationResult, model, field::Symbol) → Vector

Extract a named component from the simulation result.

# Example
```julia
P_trace = get_component(result, model, :P)
```
"""
function get_component(result::SimulationResult, model::AbstractLatentModel, field::Symbol)
    layout = state_layout(state_template(model))
    n = size(result.u, 2)
    out = zeros(n)
    for i in 1:n
        u_named = state_view(view(result.u, :, i), layout)
        out[i] = getproperty(u_named, field)
    end
    return out
end

export simulate, get_component
