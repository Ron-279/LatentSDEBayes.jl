### A Pluto.jl notebook ###
# v0.20.22

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 10000000-0000-0000-0000-000000000001
begin
	import Pkg
	Pkg.activate(joinpath(@__DIR__, "..", ".."))  # LatentSDEBayes.jl repo root
	Pkg.instantiate()
end

# ╔═╡ 10000000-0000-0000-0000-000000000002
using LatentSDEBayes, ComponentArrays, Random, Plots, PlutoUI, LaTeXStrings, Measures, Colors, Plots.PlotMeasures; gr()

# ╔═╡ 10000000-0000-0000-0000-000000000004
include(joinpath(@__DIR__, "volcano_models.jl"))

# ╔═╡ 10000000-0000-0000-0000-000000000003
TableOfContents()

# ╔═╡ 20000000-0000-0000-0000-000000000001
md" # Notebook 1 — Latent SDE: Volcano CAF Dynamics"

# ╔═╡ 20000000-0000-0000-0000-000000000002
md"""
**Goal:** Verify the `LatentSDEBayes.jl` package machinery for the latent model:
1. Define `VolcanoLatentModel` (drift, diffusion, state template)
2. Test `StateViews` (zero-copy named access over raw vectors)
3. Simulate trajectories via `LatentSDEBayes.simulate`
4. Visualize $P(t)$ and $\delta(t)$ time series and phase portraits
"""

# ╔═╡ 30000000-0000-0000-0000-000000000001
md" # Dynamical System"

# ╔═╡ 30000000-0000-0000-0000-000000000002
md""" ```math
\begin{align}
\text{Fast Dynamics} : \quad \dot{P} &= -2\gamma (P+1)\left(P+\frac{1}{\beta}\right)\left(2P+1+\frac{1}{\beta}\right) - \kappa(\delta-0.5) + I \\[10pt]
\text{Slow Dynamics} : \quad \dot{\delta} &= \varepsilon\,\left[\sigma\big(m \cdot P\big)-\delta\right] \\[8pt]
\text{with} \quad \sigma(x) &= \frac{1}{1+e^{-x}}
\end{align}
```
"""

# ╔═╡ 30000000-0000-0000-0000-000000000003
md"""
| Symbol | Description |
|:------:|:------------|
| $P(t)$ | Fast pressure gradient variable |
| $\delta(t)$ | Slow core-radius fraction variable |
| $\gamma$ | Relaxation strength |
| $\kappa$ | Linear coupling gain |
| $I$ | External forcing |
| $\varepsilon = 1/\tau$ | Time-scale separation parameter |
| $m$ | Sigmoid steepness |
| $\sigma(\cdot)$ | Logistic switch mapping $\mathbb{R}\to(0,1)$ |
| $\sigma_P$ | Fast noise amplitude |
| $\sigma_\delta$ | Slow noise amplitude (scaled by $\delta(1-\delta)$) |
"""

# ╔═╡ 30000000-0000-0000-0000-000000000004
md""" ```math
\begin{align}
dP &= f_P(P,\delta)\,dt + \sigma_P\,dW_1 \\[6pt]
d\delta &= f_\delta(P,\delta)\,dt + \sigma_\delta\,\delta(1-\delta)\,dW_2
\end{align}
```
"""

# ╔═╡ 40000000-0000-0000-0000-000000000001
md" # Model Instantiation & StateView Test"

# ╔═╡ 40000000-0000-0000-0000-000000000002
begin
	model = VolcanoLatentModel()
	u0_template = LatentSDEBayes.state_template(model)
	d = LatentSDEBayes.state_dim(model)
	println("State dim = $d, fields = $(keys(u0_template))")
	println("Noise type = $(LatentSDEBayes.noise_type(model))")
end

# ╔═╡ 40000000-0000-0000-0000-000000000003
md"### StateView Bridge Test"

# ╔═╡ 40000000-0000-0000-0000-000000000004
begin
	layout = LatentSDEBayes.state_layout(u0_template)
	X_test = rand(2, 5)
	u_view = LatentSDEBayes.state_view(view(X_test, :, 1), layout)
	
	println("u_view.P = $(u_view.P), u_view.delta = $(u_view.delta)")
	println("Same memory? ", u_view.P === X_test[1,1])
	
	# Mutation test
	u_view.P = 99.0
	@assert X_test[1, 1] ≈ 99.0 "Mutation through view must write to matrix"
	println("✅ state_view works: zero-copy named access confirmed")
	
	# Allocation test
	_ = LatentSDEBayes.state_view(view(X_test, :, 1), layout)  # warmup
	allocs = @allocated LatentSDEBayes.state_view(view(X_test, :, 1), layout)
	println("Allocations for state_view: $allocs bytes", allocs == 0 ? " ✅" : " ⚠️")
end

# ╔═╡ 40000000-0000-0000-0000-000000000005
md"### Drift & Diffusion Spot Check"

# ╔═╡ 40000000-0000-0000-0000-000000000006
begin
	theta_default = VolcanoParams{Float64}()
	
	x_spot = [0.0, 0.5]  # P ≈ 0, δ = 0.5
	u_spot = LatentSDEBayes.state_view(x_spot, layout)
	
	du_buf = zeros(2)
	du_spot = LatentSDEBayes.state_view(du_buf, layout)
	g_buf = zeros(2)
	g_spot = LatentSDEBayes.state_view(g_buf, layout)
	
	LatentSDEBayes.drift!(du_spot, model, u_spot, theta_default, 0.0)
	LatentSDEBayes.diffusion!(g_spot, model, u_spot, theta_default, 0.0)
	
	println("Drift  at (P=0, δ=0.5): dP = $(round(du_buf[1], sigdigits=4)), dδ = $(round(du_buf[2], sigdigits=4))")
	println("Diffusion at (P=0, δ=0.5): gP = $(round(g_buf[1], sigdigits=4)), gδ = $(round(g_buf[2], sigdigits=4))")
end

# ╔═╡ 50000000-0000-0000-0000-000000000001
md" # Parameter Settings"

# ╔═╡ 50000000-0000-0000-0000-000000000002
md"""
**γ:** $(@bind γ_sl Slider(0.0:1.0:100.0, default=69.0, show_value=true))  
**κ:** $(@bind κ_sl Slider(0.0:0.005:2.0, default=0.57, show_value=true))  

**I:** $(@bind I_sl Slider(-0.5:0.005:0.5, default=0.025, show_value=true))  
**m:** $(@bind m_sl Slider(0.0:0.5:70.0, default=34.5, show_value=true))  
**ε = 1/τ:** $(@bind ε_sl Slider(vcat(-15.0:0.1:-0.1, 0.1:0.1:15.0), default=4.3, show_value=true))
"""

# ╔═╡ 50000000-0000-0000-0000-000000000003
md"""
**Fast noise σP:** $(@bind σP_sl Slider(0.0:1e-5:5e-3, default=27e-4, show_value=true))  
**Slow noise σδ (×δ(1-δ)):** $(@bind σδ_sl Slider(0.0:1e-4:2e-1, default=5e-3, show_value=true))
"""

# ╔═╡ 50000000-0000-0000-0000-000000000004
md"""
**Simulation time T:** $(@bind T_sim Slider(50.0:50.0:500.0, default=200.0, show_value=true))  
**dt (integration):** $(@bind dt_sim Slider(0.001:0.001:0.05, default=0.005, show_value=true))  
**Save interval:** $(@bind save_dt_sim Slider(0.01:0.01:1.0, default=0.05, show_value=true))
"""

# ╔═╡ 50000000-0000-0000-0000-000000000005
begin
	theta_slider = VolcanoParams(
		sde = VolcanoSDEParams(
			gamma = Float64(γ_sl),
			kappa = Float64(κ_sl),
			I_ext = Float64(I_sl),
			m     = Float64(m_sl),
			epsilon = Float64(ε_sl),
			sigma_P = Float64(σP_sl),
			sigma_delta = Float64(σδ_sl),
		),
		obs = VolcanoObsParams{Float64}(),
		M = 10.0,
	)
	println("θ.sde.gamma = $(theta_slider.sde.gamma), θ.sde.kappa = $(theta_slider.sde.kappa)")
end

# ╔═╡ 60000000-0000-0000-0000-000000000001
md" # Forward Simulation"

# ╔═╡ 60000000-0000-0000-0000-000000000002
begin
	rng_sim = Random.Xoshiro(42)
	u0 = ComponentArray(P=-0.9, delta=0.5)
	
	result = LatentSDEBayes.simulate(
		rng_sim, model, theta_slider, u0,
		(0.0, Float64(T_sim)),
		Float64(dt_sim);
		save_dt = Float64(save_dt_sim)
	)
	
	P_trace = LatentSDEBayes.get_component(result, model, :P)
	δ_trace = LatentSDEBayes.get_component(result, model, :delta)
	t_trace = result.t
	
	println("Simulated $(length(t_trace)) time points, t ∈ [$(t_trace[1]), $(t_trace[end])]")
end

# ╔═╡ 70000000-0000-0000-0000-000000000001
md" # Time Series"

# ╔═╡ 70000000-0000-0000-0000-000000000002
begin
	p_P = plot(t_trace, P_trace,
		label = L"P(t)",
		color = :steelblue,
		linewidth = 0.8,
		ylabel = L"P",
		title = "Fast Variable — Pressure",
		framestyle = :box,
		fontfamily = "Times",
		guidefontsize = 10,
		tickfontsize = 8,
		legend = :topright,
		size = (700, 250),
		margin = 5mm,
	)
	
	p_δ = plot(t_trace, δ_trace,
		label = L"\delta(t)",
		color = :firebrick,
		linewidth = 0.8,
		xlabel = "Time",
		ylabel = L"\delta",
		title = "Slow Variable — Annulus Fraction",
		framestyle = :box,
		fontfamily = "Times",
		guidefontsize = 10,
		tickfontsize = 8,
		legend = :topright,
		size = (700, 250),
		margin = 5mm,
	)
	
	plot(p_P, p_δ, layout=(2,1), size=(700, 500))
end

# ╔═╡ 80000000-0000-0000-0000-000000000001
md" # Phase Portrait"

# ╔═╡ 80000000-0000-0000-0000-000000000002
begin
	p_phase = plot(P_trace, δ_trace,
		label = "Trajectory",
		color = :black,
		alpha = 0.5,
		linewidth = 0.5,
		xlabel = L"P",
		ylabel = L"\delta",
		title = "Phase Portrait",
		framestyle = :box,
		fontfamily = "Times",
		guidefontsize = 10,
		tickfontsize = 8,
		size = (600, 500),
		margin = 5mm,
		legend = :topright,
		background_color_legend = RGBA(1,1,1,0.8),
	)
	
	scatter!(p_phase, [P_trace[1]], [δ_trace[1]],
		label = "Start",
		color = :cyan,
		markershape = :star5,
		markersize = 10,
		markerstrokecolor = :black,
		markerstrokewidth = 1,
	)
	
	scatter!(p_phase, [P_trace[end]], [δ_trace[end]],
		label = "End",
		color = :red,
		markershape = :circle,
		markersize = 8,
		markerstrokecolor = :black,
		markerstrokewidth = 1,
	)
	
	p_phase
end

# ╔═╡ 90000000-0000-0000-0000-000000000001
md" # Parameter Sensitivity"

# ╔═╡ 90000000-0000-0000-0000-000000000002
md"""
**Sweep parameter:** $(@bind sweep_param Select(["gamma", "kappa", "epsilon", "sigma_P"], default="gamma"))
"""

# ╔═╡ 90000000-0000-0000-0000-000000000003
begin
	sweep_vals = Dict(
		"gamma"   => [40.0, 55.0, 69.0, 85.0],
		"kappa"   => [0.2, 0.4, 0.57, 0.8],
		"epsilon" => [1.0, 3.0, 4.3, 8.0],
		"sigma_P" => [0.001, 0.0027, 0.005, 0.01],
	)[sweep_param]
	
	p_sweep = plot(
		xlabel = "Time",
		ylabel = L"P",
		title = "Effect of $(sweep_param) on pressure dynamics",
		framestyle = :box,
		fontfamily = "Times",
		size = (700, 350),
		margin = 5mm,
		legend = :topright,
		background_color_legend = RGBA(1,1,1,0.8),
	)
	
	for val in sweep_vals
		# Build modified params
		sde_fields = Dict{Symbol,Any}()
		for fn in fieldnames(VolcanoSDEParams)
			sde_fields[fn] = getfield(theta_slider.sde, fn)
		end
		sde_fields[Symbol(sweep_param)] = val
		
		theta_mod = VolcanoParams(
			sde = VolcanoSDEParams(; sde_fields...),
			obs = theta_slider.obs,
			M = theta_slider.M,
		)
		
		rng_sweep = Random.Xoshiro(42)
		res = LatentSDEBayes.simulate(
			rng_sweep, model, theta_mod, u0,
			(0.0, min(Float64(T_sim), 100.0)),
			Float64(dt_sim);
			save_dt = Float64(save_dt_sim)
		)
		P_sw = LatentSDEBayes.get_component(res, model, :P)
		plot!(p_sweep, res.t, P_sw, linewidth=0.8, label="$(sweep_param) = $val")
	end
	
	p_sweep
end

# ╔═╡ a0000000-0000-0000-0000-000000000001
md"""
# Next Steps

✅ **What works now:**
- `VolcanoLatentModel` with named state access via `ComponentArray`
- `state_view` bridge (zero-copy named access over raw storage)
- `drift!` and `diffusion!` with `p.sde.*` access pattern
- Forward simulation via `LatentSDEBayes.simulate`
- Interactive parameter exploration with sliders

📋 **Notebook 2** will add:
- `VolcanoObsModel` with stateful degassing channel
- Synthetic observation generation ($Q_T \to$ lake height, $Q_2 \to$ degassing)
- `loglik_step` testing
"""

# ╔═╡ Cell order:
# ╠═10000000-0000-0000-0000-000000000001
# ╠═10000000-0000-0000-0000-000000000002
# ╠═10000000-0000-0000-0000-000000000003
# ╠═10000000-0000-0000-0000-000000000004
# ╟─20000000-0000-0000-0000-000000000001
# ╟─20000000-0000-0000-0000-000000000002
# ╟─30000000-0000-0000-0000-000000000001
# ╟─30000000-0000-0000-0000-000000000002
# ╟─30000000-0000-0000-0000-000000000003
# ╟─30000000-0000-0000-0000-000000000004
# ╟─40000000-0000-0000-0000-000000000001
# ╠═40000000-0000-0000-0000-000000000002
# ╟─40000000-0000-0000-0000-000000000003
# ╠═40000000-0000-0000-0000-000000000004
# ╟─40000000-0000-0000-0000-000000000005
# ╠═40000000-0000-0000-0000-000000000006
# ╟─50000000-0000-0000-0000-000000000001
# ╟─50000000-0000-0000-0000-000000000002
# ╟─50000000-0000-0000-0000-000000000003
# ╟─50000000-0000-0000-0000-000000000004
# ╠═50000000-0000-0000-0000-000000000005
# ╟─60000000-0000-0000-0000-000000000001
# ╠═60000000-0000-0000-0000-000000000002
# ╟─70000000-0000-0000-0000-000000000001
# ╠═70000000-0000-0000-0000-000000000002
# ╟─80000000-0000-0000-0000-000000000001
# ╠═80000000-0000-0000-0000-000000000002
# ╟─90000000-0000-0000-0000-000000000001
# ╟─90000000-0000-0000-0000-000000000002
# ╠═90000000-0000-0000-0000-000000000003
# ╟─a0000000-0000-0000-0000-000000000001
