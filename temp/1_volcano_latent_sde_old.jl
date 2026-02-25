### A Pluto.jl notebook ###
# v0.20.22

using Markdown
using InteractiveUtils

# ╔═╡ 1a000000-0000-0000-0000-000000000001
begin
	# ── Environment setup ────────────────────────────────
	# Adjust this path to where your LatentSDEBayes.jl repo lives:
	import Pkg
	Pkg.activate(joinpath(@__DIR__, "..", ".."))  # repo root
	Pkg.instantiate()
end

# ╔═╡ 1b000000-0000-0000-0000-000000000002
begin
	using LatentSDEBayes
	using ComponentArrays
	using Random
	using CairoMakie   # or GLMakie / WGLMakie — install separately
end

# ╔═╡ 2a000000-0000-0000-0000-000000000004
# Load the volcano model definitions
include(joinpath(@__DIR__, "volcano_models.jl"))

# ╔═╡ 1c000000-0000-0000-0000-000000000003
md"""
# Notebook 1: Latent SDE — Volcano CAF Dynamics

**Goal:** Verify that the package machinery works end-to-end for the latent model:
1. Define `VolcanoLatentModel` (drift, diffusion, state template)
2. Test `StateViews` (zero-copy named access over raw vectors)
3. Simulate trajectories using `LatentSDEBayes.simulate`
4. Visualize P(t) and δ(t) phase portraits

This notebook imports the model definitions from `volcano_models.jl`.
"""

# ╔═╡ 3a000000-0000-0000-0000-000000000005
md"""
## 1. Instantiate Model and Parameters
"""

# ╔═╡ 3b000000-0000-0000-0000-000000000006
begin
	model = VolcanoLatentModel()
	theta = VolcanoParams{Float64}()

	# Verify state template
	u0_template = LatentSDEBayes.state_template(model)
	@info "State dim" d=LatentSDEBayes.state_dim(model) names=keys(u0_template)
	@info "Noise type" noise=LatentSDEBayes.noise_type(model)
end

# ╔═╡ 4a000000-0000-0000-0000-000000000007
md"""
## 2. Test StateViews Bridge

Verify that `state_view` provides named access without allocation.
"""

# ╔═╡ 4b000000-0000-0000-0000-000000000008
begin
	# Create a layout from the template
	layout = LatentSDEBayes.state_layout(u0_template)

	# Simulate a particle matrix (d × N)
	N_test = 5
	X_test = rand(2, N_test)

	# Wrap column 1 as a named view
	u_view = LatentSDEBayes.state_view(view(X_test, :, 1), layout)

	@info "Named access test" P=u_view.P delta=u_view.delta
	@info "Same memory?" same=(u_view.P === X_test[1,1])

	# Mutation test
	u_view.P = 99.0
	@assert X_test[1, 1] ≈ 99.0 "Mutation through view should write to matrix"
	@info "✅ state_view works: zero-copy named access confirmed"
end

# ╔═╡ 4c000000-0000-0000-0000-000000000009
begin
	# Allocation test (after warmup)
	_ = LatentSDEBayes.state_view(view(X_test, :, 1), layout)  # warmup
	allocs = @allocated LatentSDEBayes.state_view(view(X_test, :, 1), layout)
	@info "Allocations for state_view" bytes=allocs
	if allocs == 0
		@info "✅ Zero allocations confirmed"
	else
		@warn "⚠️ state_view allocates $allocs bytes — investigate"
	end
end

# ╔═╡ 5a000000-0000-0000-0000-000000000010
md"""
## 3. Test Drift and Diffusion

Evaluate drift! and diffusion! on a test state to verify the physics.
"""

# ╔═╡ 5b000000-0000-0000-0000-000000000011
begin
	# Test state near equilibrium
	x_test = [0.0, 0.5]   # P ≈ 0, δ = 0.5
	u_test = LatentSDEBayes.state_view(x_test, layout)

	du_buf = zeros(2)
	du_test = LatentSDEBayes.state_view(du_buf, layout)

	g_buf = zeros(2)
	g_test = LatentSDEBayes.state_view(g_buf, layout)

	LatentSDEBayes.drift!(du_test, model, u_test, theta, 0.0)
	LatentSDEBayes.diffusion!(g_test, model, u_test, theta, 0.0)

	@info "Drift at (P=0, δ=0.5)" dP=du_buf[1] ddelta=du_buf[2]
	@info "Diffusion at (P=0, δ=0.5)" gP=g_buf[1] gdelta=g_buf[2]
end

# ╔═╡ 6a000000-0000-0000-0000-000000000012
md"""
## 4. Forward Simulation

Use `LatentSDEBayes.simulate` to generate a trajectory and visualize.
"""

# ╔═╡ 6b000000-0000-0000-0000-000000000013
begin
	rng = Random.Xoshiro(42)
	u0 = ComponentArray(P=0.0, delta=0.5)

	# Simulate for 100 time units, dt=0.005, save every 0.05
	result = LatentSDEBayes.simulate(
		rng, model, theta, u0,
		(0.0, 100.0),
		0.005;
		save_dt = 0.05
	)

	@info "Simulation complete" n_saved=length(result.t) t_range=(result.t[1], result.t[end])
end

# ╔═╡ 7a000000-0000-0000-0000-000000000014
md"""
## 5. Visualization
"""

# ╔═╡ 7b000000-0000-0000-0000-000000000015
begin
	P_trace = LatentSDEBayes.get_component(result, model, :P)
	δ_trace = LatentSDEBayes.get_component(result, model, :delta)

	fig = Figure(size=(900, 600))

	# Time series
	ax1 = Axis(fig[1, 1], xlabel="Time", ylabel="P (pressure)",
			   title="Volcano CAF — Latent Dynamics")
	lines!(ax1, result.t, P_trace, color=:steelblue, linewidth=0.5)

	ax2 = Axis(fig[2, 1], xlabel="Time", ylabel="δ (annulus fraction)")
	lines!(ax2, result.t, δ_trace, color=:firebrick, linewidth=0.5)

	# Phase portrait
	ax3 = Axis(fig[1:2, 2], xlabel="P", ylabel="δ",
			   title="Phase Portrait")
	lines!(ax3, P_trace, δ_trace, color=(:black, 0.3), linewidth=0.3)
	scatter!(ax3, [P_trace[1]], [δ_trace[1]], color=:green, markersize=10,
			 label="start")
	scatter!(ax3, [P_trace[end]], [δ_trace[end]], color=:red, markersize=10,
			 label="end")
	axislegend(ax3, position=:lt)

	fig
end

# ╔═╡ 8a000000-0000-0000-0000-000000000016
md"""
## 6. Parameter Sensitivity Check

Quick sweep: vary γ (relaxation strength) and see how trajectories change.
"""

# ╔═╡ 8b000000-0000-0000-0000-000000000017
begin
	gammas = [40.0, 69.0, 85.0]
	fig2 = Figure(size=(900, 400))
	ax_sweep = Axis(fig2[1, 1], xlabel="Time", ylabel="P",
					title="Effect of γ on pressure dynamics")

	for (i, γ_val) in enumerate(gammas)
		theta_mod = VolcanoParams(
			sde = VolcanoSDEParams(gamma=γ_val),
			obs = theta.obs,
			M = theta.M,
		)
		rng_sweep = Random.Xoshiro(42)  # same seed for comparison
		res = LatentSDEBayes.simulate(rng_sweep, model, theta_mod, u0,
									   (0.0, 50.0), 0.005; save_dt=0.05)
		P_sweep = LatentSDEBayes.get_component(res, model, :P)
		lines!(ax_sweep, res.t, P_sweep, linewidth=0.7,
			   label="γ = $γ_val")
	end
	axislegend(ax_sweep, position=:rt)
	fig2
end

# ╔═╡ 9a000000-0000-0000-0000-000000000018
md"""
## 7. Next Steps

✅ **What works now:**
- `VolcanoLatentModel` with named state access
- `state_view` bridge (zero-copy)
- `drift!` and `diffusion!` with `p.sde.*` access pattern
- Forward simulation via `LatentSDEBayes.simulate`
- Component extraction and visualization

📋 **Notebook 2** will add:
- `VolcanoObsModel` with stateful degassing channel
- Synthetic observation generation from the simulated trajectory
- `loglik_step` testing
"""

# ╔═╡ Cell order:
# ╟─1a000000-0000-0000-0000-000000000001
# ╠═1b000000-0000-0000-0000-000000000002
# ╟─1c000000-0000-0000-0000-000000000003
# ╠═2a000000-0000-0000-0000-000000000004
# ╠═3a000000-0000-0000-0000-000000000005
# ╠═3b000000-0000-0000-0000-000000000006
# ╟─4a000000-0000-0000-0000-000000000007
# ╠═4b000000-0000-0000-0000-000000000008
# ╠═4c000000-0000-0000-0000-000000000009
# ╟─5a000000-0000-0000-0000-000000000010
# ╠═5b000000-0000-0000-0000-000000000011
# ╟─6a000000-0000-0000-0000-000000000012
# ╠═6b000000-0000-0000-0000-000000000013
# ╟─7a000000-0000-0000-0000-000000000014
# ╠═7b000000-0000-0000-0000-000000000015
# ╟─8a000000-0000-0000-0000-000000000016
# ╠═8b000000-0000-0000-0000-000000000017
# ╟─9a000000-0000-0000-0000-000000000018
