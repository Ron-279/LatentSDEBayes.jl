# =========================================================
#  Parameters.jl — FieldPath, transforms, ParameterSpec → CompiledSpec
#
#  Design philosophy:
#    Scientists define params with readable Pair syntax:
#      ParameterSpec(free=[...], priors=[FP => Dist, ...], transforms=[FP => T, ...])
#    Then `compile(spec, theta_template)` produces a CompiledSpec with:
#      • Typed NTuples (no Dict lookups)
#      • @generated zero-cost field access via Val
#      • Named output for MCMCChain
#    The MCMC inner loop uses CompiledSpec exclusively.
# =========================================================

using Distributions

# ─────────────────────────────────────────────────────────
#  FieldPath: user-friendly named path into nested structs
# ─────────────────────────────────────────────────────────

"""
    FieldPath(segments...)

A path into a nested struct.  `FieldPath(:sde, :gamma)` → `theta.sde.gamma`.
"""
struct FieldPath
    segments::Tuple{Vararg{Symbol}}
end
FieldPath(s::Symbol...) = FieldPath(s)

function Base.show(io::IO, fp::FieldPath)
    print(io, join(string.(fp.segments), "."))
end
Base.hash(fp::FieldPath, h::UInt) = hash(fp.segments, h)
Base.:(==)(a::FieldPath, b::FieldPath) = a.segments == b.segments

"""Flat name for display: FieldPath(:sde, :gamma) → :sde_gamma"""
flat_name(fp::FieldPath) = Symbol(join(string.(fp.segments), "_"))

export FieldPath, flat_name

# ─────────────────────────────────────────────────────────
#  Zero-cost field access via @generated + Val
# ─────────────────────────────────────────────────────────

"""
    _getpath(obj, ::Val{P}) where P

Compile-time generated field access.  `_getpath(theta, Val((:sde,:gamma)))`
compiles to `theta.sde.gamma` with zero overhead.
"""
@generated function _getpath(obj, ::Val{P}) where {P}
    expr = :obj
    for s in P
        expr = Expr(:., expr, QuoteNode(s))
    end
    return expr
end

"""
    _setpath(obj, ::Val{P}, val) where P

Reconstruct immutable struct with one field replaced.
Uses ntuple for allocation-free construction.
"""
@generated function _setpath(obj, ::Val{P}, val) where {P}
    if length(P) == 1
        field = P[1]
        quote
            fnames = fieldnames(typeof(obj))
            vals = ntuple(length(fnames)) do i
                @inbounds fnames[i] === $(QuoteNode(field)) ? val : getfield(obj, fnames[i])
            end
            typeof(obj)(vals...)
        end
    else
        field = P[1]
        rest = P[2:end]
        quote
            sub = getfield(obj, $(QuoteNode(field)))
            new_sub = _setpath(sub, Val($rest), val)
            fnames = fieldnames(typeof(obj))
            vals = ntuple(length(fnames)) do i
                @inbounds fnames[i] === $(QuoteNode(field)) ? new_sub : getfield(obj, fnames[i])
            end
            typeof(obj)(vals...)
        end
    end
end

# Runtime wrappers for user code
getpath(obj, fp::FieldPath) = _getpath(obj, Val(fp.segments))
setpath(obj, fp::FieldPath, val) = _setpath(obj, Val(fp.segments), val)

export getpath, setpath

# ─────────────────────────────────────────────────────────
#  Transforms (unconstrained φ ↔ constrained θ)
# ─────────────────────────────────────────────────────────

abstract type AbstractTransform end

struct IdentityTransform <: AbstractTransform end
struct LogTransform      <: AbstractTransform end

struct LogitTransform <: AbstractTransform
    lo::Float64
    hi::Float64
end

@inline apply_transform(::IdentityTransform, φ) = (φ, 0.0)

@inline function apply_transform(::LogTransform, φ)
    θ = exp(φ)
    return θ, φ   # log|dθ/dφ| = log(exp(φ)) = φ
end

@inline function apply_transform(t::LogitTransform, φ)
    s = inv(1.0 + exp(-φ))
    θ = t.lo + (t.hi - t.lo) * s
    logJ = log(t.hi - t.lo) + log(s) + log(1.0 - s)
    return θ, logJ
end

@inline inverse_transform(::IdentityTransform, θ) = θ
@inline inverse_transform(::LogTransform, θ) = log(θ)
@inline function inverse_transform(t::LogitTransform, θ)
    s = (θ - t.lo) / (t.hi - t.lo)
    return log(s / (1.0 - s))
end

export AbstractTransform, IdentityTransform, LogTransform, LogitTransform
export apply_transform, inverse_transform

# ─────────────────────────────────────────────────────────
#  ParameterSpec (user-facing, accepts Pair syntax)
# ─────────────────────────────────────────────────────────

"""
    ParameterSpec

User-friendly declaration of free parameters, priors, and transforms.
Accepts Pair syntax for readability:

```julia
spec = ParameterSpec(
    free = [FieldPath(:sde,:gamma), FieldPath(:sde,:kappa)],
    priors = [
        FieldPath(:sde,:gamma) => Uniform(50.0, 90.0),
        FieldPath(:sde,:kappa) => Normal(0.5, 0.2),
    ],
    transforms = [
        FieldPath(:sde,:sigma_P) => LogTransform(),
    ],
)
```

Call `compile(spec, theta_template)` to produce a fast `CompiledSpec`.
"""
struct ParameterSpec
    free::Vector{FieldPath}
    priors::Dict{FieldPath, Distribution}
    transforms::Dict{FieldPath, AbstractTransform}
end

function ParameterSpec(;
    free::Union{Vector{FieldPath}, Tuple{Vararg{FieldPath}}},
    priors,
    transforms = (),
)
    free_vec = collect(FieldPath, free)

    prior_dict = Dict{FieldPath, Distribution}()
    for (fp, d) in priors
        prior_dict[fp] = d
    end

    trans_dict = Dict{FieldPath, AbstractTransform}()
    for (fp, t) in transforms
        trans_dict[fp] = t
    end
    # Default: IdentityTransform for any unspecified
    for fp in free_vec
        if !haskey(trans_dict, fp)
            trans_dict[fp] = IdentityTransform()
        end
    end

    return ParameterSpec(free_vec, prior_dict, trans_dict)
end

n_free(spec::ParameterSpec) = length(spec.free)

export ParameterSpec, n_free

# ─────────────────────────────────────────────────────────
#  CompiledSpec (production: typed tuples, @generated loops)
# ─────────────────────────────────────────────────────────

"""
    CompiledSpec{VP, TR, PR, Θ}

Compiled (fast) parameter specification.  All transforms, priors,
and field paths stored as typed Tuples for zero-overhead iteration.

Create via `compile(spec, theta_template)`.

Fields:
- `val_paths` — Tuple of `Val{(:sde,:gamma)}` etc. for @generated dispatch
- `transforms` — heterogeneous Tuple of concrete transforms
- `priors` — heterogeneous Tuple of concrete priors
- `names` — Vector{Symbol} of human-readable flat names
- `theta_template` — struct template for reconstruction in unpack
- `n_free` — number of free parameters
"""
struct CompiledSpec{VP, TR, PR, Θ}
    val_paths::VP
    transforms::TR
    priors::PR
    names::Vector{Symbol}
    theta_template::Θ
    n_free::Int
end

"""
    compile(spec::ParameterSpec, theta_template) → CompiledSpec

Lock in the parameter types and produce a fast, fully-typed spec.
"""
function compile(spec::ParameterSpec, theta_template)
    n = n_free(spec)
    vp = ntuple(i -> Val(spec.free[i].segments), n)
    tr = ntuple(i -> spec.transforms[spec.free[i]], n)
    pr = ntuple(i -> spec.priors[spec.free[i]], n)
    nm = [flat_name(fp) for fp in spec.free]
    return CompiledSpec(vp, tr, pr, nm, theta_template, n)
end

export CompiledSpec, compile

# ─────────────────────────────────────────────────────────
#  Pack / Unpack / log_prior (fast, on CompiledSpec)
# ─────────────────────────────────────────────────────────

"""
    pack(theta, cspec) → Vector{Float64}

Extract free parameters, apply inverse transforms → unconstrained φ.
"""
function pack(theta, cspec::CompiledSpec)
    φ = Vector{Float64}(undef, cspec.n_free)
    _pack_loop!(φ, theta, cspec.val_paths, cspec.transforms)
    return φ
end

@generated function _pack_loop!(φ, theta, vp::VP, tr::TR) where {VP<:Tuple, TR<:Tuple}
    N = length(VP.parameters)
    exprs = [:(φ[$i] = inverse_transform(tr[$i], _getpath(theta, vp[$i]))) for i in 1:N]
    return Expr(:block, exprs..., :nothing)
end

"""
    unpack(phi, cspec) → (theta_new, log_jacobian)

Map unconstrained φ → named parameter struct + Jacobian correction.
"""
function unpack(φ::AbstractVector{<:Real}, cspec::CompiledSpec)
    return _unpack_loop(φ, cspec.theta_template, cspec.val_paths, cspec.transforms)
end

@generated function _unpack_loop(φ, theta, vp::VP, tr::TR) where {VP<:Tuple, TR<:Tuple}
    N = length(VP.parameters)
    exprs = []
    for i in 1:N
        push!(exprs, quote
            let (θ_val, logJ) = apply_transform(tr[$i], φ[$i])
                theta = _setpath(theta, vp[$i], θ_val)
                total_logJ += logJ
            end
        end)
    end
    return quote
        total_logJ = 0.0
        $(exprs...)
        return theta, total_logJ
    end
end

"""
    log_prior(theta, cspec) → Float64

Sum of log-prior densities for all free parameters.
"""
function log_prior(theta, cspec::CompiledSpec)
    return _logprior_loop(theta, cspec.val_paths, cspec.priors)
end

@generated function _logprior_loop(theta, vp::VP, pr::PR) where {VP<:Tuple, PR<:Tuple}
    N = length(VP.parameters)
    exprs = [:(lp += logpdf(pr[$i], _getpath(theta, vp[$i]))) for i in 1:N]
    return quote
        lp = 0.0
        $(exprs...)
        return lp
    end
end

export pack, unpack, log_prior

# ─────────────────────────────────────────────────────────
#  Convenience: accept raw ParameterSpec (auto-compiles)
# ─────────────────────────────────────────────────────────

pack(theta, spec::ParameterSpec) = pack(theta, compile(spec, theta))
function unpack(φ::AbstractVector, theta_template, spec::ParameterSpec)
    return unpack(φ, compile(spec, theta_template))
end
log_prior(theta, spec::ParameterSpec) = log_prior(theta, compile(spec, theta))
