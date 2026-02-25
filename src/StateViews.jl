# =========================================================
#  StateViews.jl — Zero-copy named access over raw vectors
# =========================================================
#
#  The PF stores particle states as a dense Matrix{Float64} (d × N).
#  User physics code wants named access (u.P, u.delta).
#
#  StateLayout captures the axis structure once from a ComponentArray template.
#  state_view(raw_vector, layout) returns a ComponentArray *view* (no copy).
#
# =========================================================

using ComponentArrays

"""
    StateLayout{A}

Cached axis information extracted from a `ComponentArray` template.
Create once via `state_layout(template)`, then reuse for every `state_view` call.
"""
struct StateLayout{A}
    axes::A    # the Axis tuple from the template ComponentArray
    len::Int   # expected vector length
end

"""
    state_layout(template::ComponentArray) → StateLayout

Extract and cache the axis structure from a ComponentArray template.
Call once during setup (e.g., in `allocate_pf_workspace`).
"""
function state_layout(template::ComponentArray)
    ax = getaxes(template)
    return StateLayout(ax, length(template))
end

"""
    state_view(x::AbstractVector, layout::StateLayout) → ComponentArray (view)

Wrap a raw vector `x` (e.g., `view(X, :, i)`) into a ComponentArray with
named fields, **without copying or allocating**.  The returned object shares
memory with `x`.

# Example
```julia
layout = state_layout(ComponentArray(P=0.0, δ=0.0))
X = rand(2, 100)   # particle matrix
u = state_view(view(X, :, 1), layout)
u.P   # → X[1, 1]
u.δ   # → X[2, 1]
```
"""
function state_view(x::AbstractVector, layout::StateLayout)
    @boundscheck length(x) == layout.len || throw(
        DimensionMismatch("Vector length $(length(x)) ≠ layout length $(layout.len)")
    )
    return ComponentArray(x, layout.axes...)
end

export StateLayout, state_layout, state_view
