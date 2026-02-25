using Test
using LatentSDEBayes
using ComponentArrays
using Random
using Distributions
using LinearAlgebra

# ═════════════════════════════════════════════════════════════════════════
#  Test Models — minimal SDE for unit testing
# ═════════════════════════════════════════════════════════════════════════

# --- Toy OU process: dx = -α x dt + σ dW ---
struct OUModel <: LatentSDEBayes.AbstractLatentModel end
LatentSDEBayes.state_template(::OUModel) = ComponentArray(x=0.0)
LatentSDEBayes.noise_type(::OUModel) = DiagonalNoise()
@inline function LatentSDEBayes.drift!(du, ::OUModel, u, p, t)
    du.x = -p.alpha * u.x + p.mu
    nothing
end
@inline function LatentSDEBayes.diffusion!(g, ::OUModel, u, p, t)
    g.x = p.sigma
    nothing
end

# --- 2D FHN-like for multi-dim tests ---
struct FHNModel <: LatentSDEBayes.AbstractLatentModel end
LatentSDEBayes.state_template(::FHNModel) = ComponentArray(v=0.0, w=0.0)
LatentSDEBayes.noise_type(::FHNModel) = DiagonalNoise()
@inline function LatentSDEBayes.drift!(du, ::FHNModel, u, p, t)
    du.v = p.a * (u.v - u.v^3 / 3 - u.w)
    du.w = (u.v + p.b) / p.a
    nothing
end
@inline function LatentSDEBayes.diffusion!(g, ::FHNModel, u, p, t)
    g.v = p.sv
    g.w = p.sw
    nothing
end

# --- Simple observation model ---
struct LinearObs{T}
    y::T
end

struct LinearObsModel <: LatentSDEBayes.AbstractObsModel end
LatentSDEBayes.init_obs_state(::LinearObsModel, _) = nothing
function LatentSDEBayes.loglik_step(::LinearObsModel, data_k::LinearObs, u_k, theta, obs_state)
    σ = theta.obs_sigma
    z = (data_k.y - u_k.x) / σ
    ll = -0.5 * z^2 - log(σ) - 0.5 * log(2π)
    return (ll, nothing)
end

# ═════════════════════════════════════════════════════════════════════════
#  1. StateViews
# ═════════════════════════════════════════════════════════════════════════

@testset "StateViews" begin
    template = ComponentArray(P=0.0, delta=0.0)
    layout = LatentSDEBayes.state_layout(template)

    @testset "Basic access" begin
        x = [1.5, 0.7]
        u = LatentSDEBayes.state_view(x, layout)
        @test u.P ≈ 1.5
        @test u.delta ≈ 0.7
    end

    @testset "Zero-copy mutation" begin
        x = [0.0, 0.0]
        u = LatentSDEBayes.state_view(x, layout)
        u.P = 42.0
        u.delta = 99.0
        @test x[1] ≈ 42.0
        @test x[2] ≈ 99.0
    end

    @testset "Works with matrix column views" begin
        X = rand(2, 10)
        u = LatentSDEBayes.state_view(view(X, :, 3), layout)
        @test u.P ≈ X[1, 3]
        u.P = -5.0
        @test X[1, 3] ≈ -5.0  # writes through
    end

    @testset "Dimension mismatch" begin
        @test_throws DimensionMismatch LatentSDEBayes.state_view([1.0], layout)
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  2. FieldPath and getpath/setpath
# ═════════════════════════════════════════════════════════════════════════

Base.@kwdef struct InnerParams{T}
    alpha::T = 1.0
    sigma::T = 0.1
end
Base.@kwdef struct OuterParams{T}
    inner::InnerParams{T} = InnerParams{T}()
    scale::T = 5.0
end

@testset "FieldPath" begin
    @testset "flat_name" begin
        fp = FieldPath(:inner, :alpha)
        @test flat_name(fp) == :inner_alpha
    end

    @testset "getpath" begin
        p = OuterParams{Float64}()
        @test getpath(p, FieldPath(:inner, :alpha)) ≈ 1.0
        @test getpath(p, FieldPath(:scale)) ≈ 5.0
    end

    @testset "setpath" begin
        p = OuterParams{Float64}()
        p2 = setpath(p, FieldPath(:inner, :alpha), 99.0)
        @test p2.inner.alpha ≈ 99.0
        @test p2.inner.sigma ≈ 0.1  # unchanged
        @test p2.scale ≈ 5.0        # unchanged
    end

    @testset "setpath top-level" begin
        p = OuterParams{Float64}()
        p2 = setpath(p, FieldPath(:scale), 42.0)
        @test p2.scale ≈ 42.0
        @test p2.inner.alpha ≈ 1.0
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  3. Transforms
# ═════════════════════════════════════════════════════════════════════════

@testset "Transforms" begin
    @testset "IdentityTransform" begin
        θ, logJ = apply_transform(IdentityTransform(), 2.5)
        @test θ ≈ 2.5
        @test logJ ≈ 0.0
        @test inverse_transform(IdentityTransform(), 2.5) ≈ 2.5
    end

    @testset "LogTransform roundtrip" begin
        φ = 1.5
        θ, logJ = apply_transform(LogTransform(), φ)
        @test θ ≈ exp(1.5)
        @test logJ ≈ φ   # log|dθ/dφ| = φ
        φ_back = inverse_transform(LogTransform(), θ)
        @test φ_back ≈ φ
    end

    @testset "LogitTransform roundtrip" begin
        lt = LogitTransform(0.0, 1.0)
        φ = 0.0
        θ, logJ = apply_transform(lt, φ)
        @test θ ≈ 0.5
        φ_back = inverse_transform(lt, θ)
        @test φ_back ≈ φ atol=1e-12

        lt2 = LogitTransform(-2.0, 5.0)
        φ2 = 1.0
        θ2, _ = apply_transform(lt2, φ2)
        @test -2.0 < θ2 < 5.0
        @test inverse_transform(lt2, θ2) ≈ φ2 atol=1e-12
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  4. ParameterSpec and CompiledSpec
# ═════════════════════════════════════════════════════════════════════════

@testset "ParameterSpec → CompiledSpec" begin
    theta0 = OuterParams{Float64}()

    spec = ParameterSpec(
        free = [FieldPath(:inner, :alpha), FieldPath(:inner, :sigma), FieldPath(:scale)],
        priors = [
            FieldPath(:inner, :alpha) => Normal(1.0, 0.5),
            FieldPath(:inner, :sigma) => LogNormal(log(0.1), 0.5),
            FieldPath(:scale)         => Uniform(0.0, 20.0),
        ],
        transforms = [
            FieldPath(:inner, :sigma) => LogTransform(),
        ],
    )

    @test n_free(spec) == 3

    cspec = compile(spec, theta0)

    @testset "pack → unpack roundtrip" begin
        φ = pack(theta0, cspec)
        @test length(φ) == 3

        # alpha: identity → φ = theta
        @test φ[1] ≈ 1.0
        # sigma: log → φ = log(theta)
        @test φ[2] ≈ log(0.1)
        # scale: identity → φ = theta
        @test φ[3] ≈ 5.0

        theta_back, logJ = unpack(φ, cspec)
        @test theta_back.inner.alpha ≈ theta0.inner.alpha
        @test theta_back.inner.sigma ≈ theta0.inner.sigma atol=1e-12
        @test theta_back.scale ≈ theta0.scale
    end

    @testset "unpack with different values" begin
        φ = [2.0, log(0.5), 10.0]
        theta_new, logJ = unpack(φ, cspec)
        @test theta_new.inner.alpha ≈ 2.0
        @test theta_new.inner.sigma ≈ 0.5
        @test theta_new.scale ≈ 10.0
        @test logJ ≈ log(0.5)  # only sigma has LogTransform, logJ = φ = log(0.5)
    end

    @testset "log_prior" begin
        lp = log_prior(theta0, cspec)
        expected = logpdf(Normal(1.0, 0.5), 1.0) +
                   logpdf(LogNormal(log(0.1), 0.5), 0.1) +
                   logpdf(Uniform(0.0, 20.0), 5.0)
        @test lp ≈ expected
    end

    @testset "named access" begin
        @test cspec.names == [:inner_alpha, :inner_sigma, :scale]
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  5. @generated _getpath / _setpath compile-time correctness
# ═════════════════════════════════════════════════════════════════════════

@testset "Generated path access" begin
    p = OuterParams{Float64}()

    @testset "_getpath" begin
        @test LatentSDEBayes._getpath(p, Val((:inner, :alpha))) ≈ 1.0
        @test LatentSDEBayes._getpath(p, Val((:scale,))) ≈ 5.0
    end

    @testset "_setpath" begin
        p2 = LatentSDEBayes._setpath(p, Val((:inner, :alpha)), 7.7)
        @test p2.inner.alpha ≈ 7.7
        @test p2.inner.sigma ≈ 0.1  # preserved
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  6. Interfaces
# ═════════════════════════════════════════════════════════════════════════

@testset "Model interfaces" begin
    @testset "OUModel" begin
        m = OUModel()
        @test state_dim(m) == 1
        @test noise_type(m) isa DiagonalNoise
        t = state_template(m)
        @test haskey(t, :x)
    end

    @testset "FHNModel" begin
        m = FHNModel()
        @test state_dim(m) == 2
        t = state_template(m)
        @test haskey(t, :v) && haskey(t, :w)
    end

    @testset "drift!/diffusion! dispatch" begin
        m = OUModel()
        p = (alpha=1.0, sigma=0.1, mu=0.0)
        du = ComponentArray(x=0.0)
        u  = ComponentArray(x=2.0)
        g  = ComponentArray(x=0.0)

        LatentSDEBayes.drift!(du, m, u, p, 0.0)
        @test du.x ≈ -2.0  # -alpha * x + mu

        LatentSDEBayes.diffusion!(g, m, u, p, 0.0)
        @test g.x ≈ 0.1
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  7. RNG
# ═════════════════════════════════════════════════════════════════════════

@testset "RNG" begin
    @testset "Deterministic seeding" begin
        cfg = RNGConfig(42)
        r1 = make_rng(cfg)
        r2 = make_rng(cfg)
        @test rand(r1) == rand(r2)
    end

    @testset "pf_rng reproducibility" begin
        r1 = pf_rng(UInt64(42), 1, 1)
        r2 = pf_rng(UInt64(42), 1, 1)
        @test rand(r1) == rand(r2)

        r3 = pf_rng(UInt64(42), 1, 2)
        @test rand(r1) != rand(r3)  # different eval_id
    end

    @testset "seed_thread_rngs!" begin
        rngs = [Random.Xoshiro(0) for _ in 1:4]
        seed_thread_rngs!(rngs, UInt64(123))
        v1 = rand(rngs[1])
        seed_thread_rngs!(rngs, UInt64(123))
        v2 = rand(rngs[1])
        @test v1 == v2  # same seed → same stream
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  8. Simulation
# ═════════════════════════════════════════════════════════════════════════

@testset "Simulation" begin
    m = OUModel()
    p = (alpha=1.0, sigma=0.05, mu=0.0)
    u0 = ComponentArray(x=1.0)
    rng = Random.Xoshiro(42)

    @testset "Basic simulation runs" begin
        res = simulate(rng, m, p, u0, (0.0, 10.0), 0.01; save_dt=0.1)
        @test length(res.t) > 10
        @test res.t[1] ≈ 0.0
        @test res.t[end] ≈ 10.0 atol=0.2
        @test size(res.u, 1) == 1
        @test size(res.u, 2) == length(res.t)
    end

    @testset "get_component" begin
        rng2 = Random.Xoshiro(42)
        res = simulate(rng2, m, p, u0, (0.0, 5.0), 0.01; save_dt=0.1)
        xs = get_component(res, m, :x)
        @test length(xs) == length(res.t)
        @test xs[1] ≈ 1.0  # initial condition
    end

    @testset "Reproducibility" begin
        r1 = simulate(Random.Xoshiro(99), m, p, u0, (0.0, 2.0), 0.01)
        r2 = simulate(Random.Xoshiro(99), m, p, u0, (0.0, 2.0), 0.01)
        @test r1.u ≈ r2.u
    end

    @testset "OU mean reversion" begin
        # Starting at x=5, OU should revert towards mu=0
        u0_far = ComponentArray(x=5.0)
        res = simulate(Random.Xoshiro(42), m, p, u0_far, (0.0, 50.0), 0.01; save_dt=0.5)
        xs = get_component(res, m, :x)
        @test abs(xs[end]) < abs(xs[1])  # should move towards 0
    end

    @testset "2D FHN simulation" begin
        m2 = FHNModel()
        p2 = (a=3.0, b=0.2, sv=0.1, sw=0.05)
        u02 = ComponentArray(v=0.5, w=0.0)
        res = simulate(Random.Xoshiro(42), m2, p2, u02, (0.0, 10.0), 0.001; save_dt=0.1)
        vs = get_component(res, m2, :v)
        ws = get_component(res, m2, :w)
        @test length(vs) == length(ws) == length(res.t)
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  9. Particle Filter
# ═════════════════════════════════════════════════════════════════════════

@testset "Particle Filter" begin
    # Simple OU model with linear obs
    m = OUModel()
    obs_model = LinearObsModel()
    stepper = EMStepper(0.01)
    p = (alpha=1.0, sigma=0.3, mu=0.0, obs_sigma=0.5)
    u0 = ComponentArray(x=0.0)

    @testset "PFWorkspace allocation" begin
        pf_cfg = PFConfig(N=50, threaded=false)
        ws = allocate_pf_workspace(m, obs_model, stepper, p, u0, pf_cfg)
        @test length(ws.logw) == 50
        @test size(ws.X_tmp) == (1, 50)
        @test length(ws.du_per_thread) >= 1
        @test ws.stepper_workspace[1] === nothing  # EMStepper has no workspace
    end

    @testset "pf_loglik runs" begin
        # Generate some fake data
        rng = Random.Xoshiro(42)
        sim = simulate(rng, m, p, u0, (0.0, 5.0), 0.01; save_dt=1.0)
        xs = get_component(sim, m, :x)
        data = [LinearObs(xs[i] + 0.1 * randn(rng)) for i in 2:length(xs)]
        obs_times = collect(sim.t[2:end])

        pf_cfg = PFConfig(N=100, threaded=false)
        ll = pf_loglik(Random.Xoshiro(1), m, obs_model, stepper, data, p, u0, pf_cfg;
                       obs_times=obs_times)
        @test isfinite(ll)
        @test ll < 0  # log-likelihood should be negative
    end

    @testset "pf_loglik reproducibility" begin
        rng_data = Random.Xoshiro(42)
        sim = simulate(rng_data, m, p, u0, (0.0, 3.0), 0.01; save_dt=1.0)
        xs = get_component(sim, m, :x)
        data = [LinearObs(xs[i]) for i in 2:length(xs)]
        obs_times = collect(sim.t[2:end])

        pf_cfg = PFConfig(N=50, threaded=false)
        ll1 = pf_loglik(Random.Xoshiro(77), m, obs_model, stepper, data, p, u0, pf_cfg;
                        obs_times=obs_times)
        ll2 = pf_loglik(Random.Xoshiro(77), m, obs_model, stepper, data, p, u0, pf_cfg;
                        obs_times=obs_times)
        @test ll1 ≈ ll2
    end

    @testset "More particles → lower variance (basic sanity)" begin
        rng_data = Random.Xoshiro(42)
        sim = simulate(rng_data, m, p, u0, (0.0, 3.0), 0.01; save_dt=1.0)
        xs = get_component(sim, m, :x)
        data = [LinearObs(xs[i] + 0.05 * randn(rng_data)) for i in 2:length(xs)]
        obs_times = collect(sim.t[2:end])

        # Low particles
        lls_low = [pf_loglik(Random.Xoshiro(s), m, obs_model, stepper, data, p, u0,
                             PFConfig(N=20); obs_times=obs_times) for s in 1:10]
        # High particles
        lls_high = [pf_loglik(Random.Xoshiro(s), m, obs_model, stepper, data, p, u0,
                              PFConfig(N=200); obs_times=obs_times) for s in 1:10]
        @test std(lls_low) > std(lls_high) * 0.3  # rough check, more particles = less variance
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  10. Weight arithmetic
# ═════════════════════════════════════════════════════════════════════════

@testset "Weights" begin
    m = OUModel()
    obs_model = LinearObsModel()
    stepper = EMStepper(0.01)
    p = (alpha=1.0, sigma=0.1, mu=0.0, obs_sigma=0.5)
    u0 = ComponentArray(x=0.0)
    pf_cfg = PFConfig(N=10, threaded=false)
    ws = allocate_pf_workspace(m, obs_model, stepper, p, u0, pf_cfg)

    @testset "normalize_logweights!" begin
        ws.logw .= [-1.0, -2.0, -3.0, -1.5, -2.5, -4.0, -1.0, -2.0, -3.0, -1.5]
        logZ = normalize_logweights!(ws)
        @test isfinite(logZ)
        # After normalization, exp.(logw) should sum to 1
        @test sum(exp.(ws.logw)) ≈ 1.0 atol=1e-10
    end

    @testset "compute_ess" begin
        # Uniform weights → ESS = N
        fill!(ws.logw, -log(10.0))
        ess = compute_ess(ws)
        @test ess ≈ 10.0 atol=0.01
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  11. Resampling
# ═════════════════════════════════════════════════════════════════════════

@testset "Resampling" begin
    m = OUModel()
    obs_model = LinearObsModel()
    stepper = EMStepper(0.01)
    p = (alpha=1.0, sigma=0.1, mu=0.0, obs_sigma=0.5)
    u0 = ComponentArray(x=0.0)
    pf_cfg = PFConfig(N=100, threaded=false)
    ws = allocate_pf_workspace(m, obs_model, stepper, p, u0, pf_cfg)

    N = 100
    X = randn(1, N)
    aux = fill(nothing, N)

    # Give one particle all the weight
    fill!(ws.logw, -1e10)
    ws.logw[1] = 0.0
    normalize_logweights!(ws)
    compute_ess(ws)

    systematic_resample!(Random.Xoshiro(42), ws, X, aux)

    # After resampling, all particles should be copies of particle 1
    @test all(X[1, :] .≈ X[1, 1])
end

# ═════════════════════════════════════════════════════════════════════════
#  12. Proposals
# ═════════════════════════════════════════════════════════════════════════

@testset "Proposals" begin
    cfg = MCMCConfig(n_iter=100, proposal_cov=nothing)
    rng = Random.Xoshiro(42)
    φ = [0.0, 0.0, 0.0]
    φ_new = propose(rng, φ, cfg)
    @test length(φ_new) == 3
    @test φ_new != φ  # should move

    @testset "With covariance" begin
        Σ = [0.01 0.0 0.0; 0.0 0.04 0.0; 0.0 0.0 0.09]
        cfg2 = MCMCConfig(n_iter=100, proposal_cov=Σ)
        φ2 = propose(Random.Xoshiro(42), [1.0, 2.0, 3.0], cfg2)
        @test length(φ2) == 3
    end
end

# ═════════════════════════════════════════════════════════════════════════
#  13. CompiledSpec convenience wrappers
# ═════════════════════════════════════════════════════════════════════════

@testset "Convenience wrappers (auto-compile)" begin
    theta0 = OuterParams{Float64}()
    spec = ParameterSpec(
        free = [FieldPath(:inner, :alpha), FieldPath(:scale)],
        priors = [
            FieldPath(:inner, :alpha) => Normal(1.0, 0.5),
            FieldPath(:scale)         => Uniform(0.0, 20.0),
        ],
    )

    # pack/unpack with raw ParameterSpec (should auto-compile)
    φ = pack(theta0, spec)
    @test length(φ) == 2
    @test φ[1] ≈ 1.0  # alpha, identity
    @test φ[2] ≈ 5.0  # scale, identity

    lp = log_prior(theta0, spec)
    @test isfinite(lp)
end

# ═════════════════════════════════════════════════════════════════════════
#  14. EMStepper unit test
# ═════════════════════════════════════════════════════════════════════════

@testset "EMStepper" begin
    @test EMStepper(0.01).dt ≈ 0.01
    m = OUModel()
    ws_em = allocate_workspace(EMStepper(0.01), m)
    @test ws_em === nothing
end

# ═════════════════════════════════════════════════════════════════════════
#  15. MCMCChain
# ═════════════════════════════════════════════════════════════════════════

@testset "MCMCChain" begin
    names = [:alpha, :sigma]
    n = 50
    chain = MCMCChain(
        randn(n, 2),           # unconstrained
        rand(n, 2) .+ 0.5,    # constrained
        randn(n) .- 10.0,     # loglik
        randn(n) .- 10.0,     # log_posterior
        BitVector(rand(Bool, n)),
        names,
    )
    @test chain[:alpha] == chain.theta_samples[:, 1]
    @test chain[:sigma] == chain.theta_samples[:, 2]
    @test_throws ErrorException chain[:nonexistent]
    @test 0.0 <= acceptance_rate(chain) <= 1.0

    # Test show
    io = IOBuffer()
    show(io, chain)
    s = String(take!(io))
    @test contains(s, "MCMCChain")
    @test contains(s, ":alpha")
end

println("\n✅ All tests passed!")
