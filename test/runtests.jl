using Test
using LatentSDEBayes
using ComponentArrays
using Random
using Distributions

@testset "LatentSDEBayes.jl" begin

    @testset "StateViews" begin
        template = ComponentArray(P=0.0, delta=0.0)
        layout = LatentSDEBayes.state_layout(template)

        # Test state_view on a raw vector
        x = [1.5, 0.3]
        u = LatentSDEBayes.state_view(x, layout)
        @test u.P ≈ 1.5
        @test u.delta ≈ 0.3

        # Test mutation through view
        u.P = 2.0
        @test x[1] ≈ 2.0

        # Test on a matrix column view
        X = rand(2, 10)
        u2 = LatentSDEBayes.state_view(view(X, :, 3), layout)
        @test u2.P ≈ X[1, 3]

        # Test zero-allocation (after warmup)
        alloc = @allocated LatentSDEBayes.state_view(view(X, :, 1), layout)
        alloc = @allocated LatentSDEBayes.state_view(view(X, :, 1), layout)
        @test alloc == 0
    end

    @testset "Parameters - FieldPath" begin
        # Nested struct setup
        Base.@kwdef struct InnerP{T}
            gamma::T = 69.0
            sigma::T = 0.01
        end
        Base.@kwdef struct OuterP{T}
            sde::InnerP{T} = InnerP{T}()
            scale::T = 1.0
        end

        p = OuterP{Float64}()
        fp = FieldPath(:sde, :gamma)

        @test LatentSDEBayes.getpath(p, fp) ≈ 69.0

        p2 = LatentSDEBayes.setpath(p, fp, 42.0)
        @test p2.sde.gamma ≈ 42.0
        @test p2.scale ≈ 1.0   # unchanged
    end

    @testset "Parameters - pack/unpack roundtrip" begin
        Base.@kwdef struct TestSDE{T}
            a::T = 1.0
            b::T = 2.0
        end
        Base.@kwdef struct TestObs{T}
            sigma::T = 0.1
        end
        Base.@kwdef struct TestParams{T}
            sde::TestSDE{T} = TestSDE{T}()
            obs::TestObs{T} = TestObs{T}()
        end

        theta = TestParams{Float64}()
        spec = ParameterSpec(
            free = [FieldPath(:sde, :a), FieldPath(:obs, :sigma)],
            priors = [
                FieldPath(:sde, :a)    => Normal(1.0, 1.0),
                FieldPath(:obs, :sigma) => LogNormal(log(0.1), 0.5),
            ],
            transforms = [
                FieldPath(:obs, :sigma) => LogTransform(),
            ],
        )

        phi = pack(theta, spec)
        @test length(phi) == 2
        @test phi[1] ≈ 1.0   # IdentityTransform for a
        @test phi[2] ≈ log(0.1)  # LogTransform for sigma

        theta2, logJ = unpack(phi, theta, spec)
        @test theta2.sde.a ≈ 1.0
        @test theta2.obs.sigma ≈ 0.1 atol=1e-12
    end

    @testset "RNG determinism" begin
        cfg = RNGConfig(42)
        r1 = LatentSDEBayes.pf_rng(cfg.seed, 1, 0)
        r2 = LatentSDEBayes.pf_rng(cfg.seed, 1, 0)
        @test rand(r1) == rand(r2)  # same seed → same sequence

        r3 = LatentSDEBayes.pf_rng(cfg.seed, 2, 0)
        @test rand(Xoshiro(cfg.seed)) != rand(r3)  # different derivation
    end
end
