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
end

# ╔═╡ 10000000-0000-0000-0000-000000000002
using LatentSDEBayes, ComponentArrays, Random, Plots, PlutoUI, LaTeXStrings, Measures, Colors, Plots.PlotMeasures; gr()

# ╔═╡ 10000000-0000-0000-0000-000000000004
include(joinpath(@__DIR__, "volcano_models.jl"))

# ╔═╡ 10000000-0000-0000-0000-000000000003
TableOfContents()

# ╔═╡ 20000000-0000-0000-0000-000000000001
md" # CAF Model — Latent SDE (Notebook 1)"

# ╔═╡ 20000000-0000-0000-0000-000000000002
md"""
**Goal:** Verify `LatentSDEBayes.jl` package machinery for the latent model, reproducing the plots from the research notebook using the package's `simulate` function and the `volcano_models.jl` definitions.
"""

# ╔═╡ 25000000-0000-0000-0000-000000000001
md" ## Fixed Material Parameters"

# ╔═╡ 25000000-0000-0000-0000-000000000002
begin
	β_fixed = 1.2
	M_fixed = 10.0
	println("Fixed Material Parameters: β = ", β_fixed, ", M = ", M_fixed)
end

# ╔═╡ 28000000-0000-0000-0000-000000000001
md" ## Flux Regime Grid"

# ╔═╡ 28000000-0000-0000-0000-000000000002
begin
	P_range = -1.5:0.001:0.2
	δ_range = 0.01:0.01:0.999
end;

# ╔═╡ 28000000-0000-0000-0000-000000000003
begin
	fluxes_grid = [fluxes_scalar(p, δ, β_fixed, M_fixed) for δ in δ_range, p in P_range]
	Q1_matrix = first.(fluxes_grid)
	Q2_matrix = last.(fluxes_grid)
end;

# ╔═╡ 30000000-0000-0000-0000-000000000001
md" # Dynamical System"

# ╔═╡ 30000000-0000-0000-0000-000000000002
md""" ```math
\begin{align}
\text{Fast Dynamics} : \quad \dot{P} &= -2\gamma (P+1)\left(P+\frac{1}{\beta}\right)\left(2P+1+\frac{1}{\beta}\right) - \kappa(\delta-0.5) + I \\[10pt]
\text{Slow Dynamics} : \quad \dot{\delta} &= \varepsilon\,\delta(1-\delta)\Big[\sigma\big(m(P-P_c)\big)-\delta\Big] \\[8pt]
\text{with} \quad \sigma(x) &= \frac{1}{1+e^{-x}} \quad \text{and} \quad P_c = -\frac{1}{2}\left(1+\frac{1}{\beta}\right)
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
| $\tau$ | Time-scale separation parameter |
| $m$ | Sigmoid steepness |
| $P_c$ | Sigmoid midpoint in $P$ |
| $\sigma(\cdot)$ | Logistic switch mapping $\mathbb{R}\to(0,1)$ |
"""

# ╔═╡ 30000000-0000-0000-0000-000000000004
md""" ```math
\begin{align}
dP &= f_P(P,\delta)\,dt + \sigma_P\,dW_1 \\[6pt]
d\delta &= f_\delta(P,\delta)\,dt + \sigma_\delta\,\delta(1-\delta)\,dW_2
\end{align}
```
"""

# ╔═╡ 35000000-0000-0000-0000-000000000001
md" ## Parameter Settings"

# ╔═╡ 38000000-0000-0000-0000-000000000001
md" ## Model Instantiation"

# ╔═╡ 40000000-0000-0000-0000-000000000001
md" ## StateView Bridge Test"

# ╔═╡ 42000000-0000-0000-0000-000000000001
md" ## Drift & Diffusion Spot Check"

# ╔═╡ 50000000-0000-0000-0000-000000000001
md" # Forward Simulation"

# ╔═╡ 50000000-0000-0000-0000-000000000002
begin
	tspan_default = (0.0, 50.0)
	dt_default    = 0.01
	saveat_default = 0.1
end;

# ╔═╡ 60000000-0000-0000-0000-000000000001
md" # Flux Regimes & Trajectory"

# ╔═╡ 35000000-0000-0000-0000-000000000003
md"""
**γ:** $(@bind γ_sl Slider(0.0:1.0:100.0, default=69.0, show_value=true))  
**κ:** $(@bind κ_sl Slider(0.0:0.005:2.0, default=0.57, show_value=true))  

**I:** $(@bind I_sl Slider(-0.5:0.005:0.5, default=0.025, show_value=true))  
**m:** $(@bind m_sl Slider(0.0:0.5:70.0, default=34.5, show_value=true))  
**ε = 1/τ:** $(@bind ε_sl Slider(vcat(-15.0:0.1:-0.1, 0.1:0.1:15.0), default=4.3, show_value=true))
"""

# ╔═╡ 35000000-0000-0000-0000-000000000002
md"""
**Fast noise σP:** $(@bind σP_sl Slider(0.0:1e-5:5e-3, default=27e-4, show_value=true))  
**Slow noise σδ (multiplied by δ(1-δ)):** $(@bind σδ_sl Slider(0.0:1e-4:2e-1, default=5e-3, show_value=true))
"""

# ╔═╡ 38000000-0000-0000-0000-000000000002
begin
	model = VolcanoLatentModel()
	
	theta = VolcanoParams(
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
		M = M_fixed,
	)
	
	u0_template = LatentSDEBayes.state_template(model)
	println("State dim = $(LatentSDEBayes.state_dim(model)), fields = $(keys(u0_template))")
	println("Noise type = $(LatentSDEBayes.noise_type(model))")
end

# ╔═╡ 40000000-0000-0000-0000-000000000002
begin
	layout = LatentSDEBayes.state_layout(u0_template)
	X_test = rand(2, 5)
	u_view = LatentSDEBayes.state_view(view(X_test, :, 1), layout)
	
	println("u_view.P = $(u_view.P), u_view.delta = $(u_view.delta)")
	
	# Mutation test
	u_view.P = 99.0
	@assert X_test[1, 1] ≈ 99.0 "Mutation through view must write to matrix"
	println("✅ state_view: zero-copy named access confirmed")
	
	# Allocation test
	_ = LatentSDEBayes.state_view(view(X_test, :, 1), layout)
	allocs = @allocated LatentSDEBayes.state_view(view(X_test, :, 1), layout)
	println("Allocations: $allocs bytes", allocs == 0 ? " ✅" : " ⚠️")
end

# ╔═╡ 42000000-0000-0000-0000-000000000002
begin
	x_spot = [-0.9, 0.5]
	u_spot = LatentSDEBayes.state_view(x_spot, layout)
	du_buf = zeros(2)
	du_spot = LatentSDEBayes.state_view(du_buf, layout)
	g_buf = zeros(2)
	g_spot = LatentSDEBayes.state_view(g_buf, layout)
	
	LatentSDEBayes.drift!(du_spot, model, u_spot, theta, 0.0)
	LatentSDEBayes.diffusion!(g_spot, model, u_spot, theta, 0.0)
	
	println("Drift  at (P=-0.9, δ=0.5): dP = $(round(du_buf[1], sigdigits=4)), dδ = $(round(du_buf[2], sigdigits=4))")
	println("Diffusion at (P=-0.9, δ=0.5): gP = $(round(g_buf[1], sigdigits=4)), gδ = $(round(g_buf[2], sigdigits=4))")
end

# ╔═╡ 50000000-0000-0000-0000-000000000003
begin
	P0, δ0 = -0.9, 0.5
	rng_sim = Random.Xoshiro(42)
	u0 = ComponentArray(P=P0, delta=δ0)
	
	result = LatentSDEBayes.simulate(
		rng_sim, model, theta, u0,
		tspan_default,
		dt_default;
		save_dt = saveat_default
	)
	
	P_fhn_sde = LatentSDEBayes.get_component(result, model, :P)
	δ_fhn_sde = LatentSDEBayes.get_component(result, model, :delta)
	t_fhn_sde = result.t
	
	println("Simulated $(length(t_fhn_sde)) points, t ∈ [$(t_fhn_sde[1]), $(t_fhn_sde[end])]")
end

# ╔═╡ 60000000-0000-0000-0000-000000000002
begin
	QT_matrix = Q1_matrix .+ Q2_matrix
	
	# Regime classification
	R = zeros(size(Q1_matrix))
	@. R[ (Q1_matrix > 0) & (Q2_matrix < 0) & (QT_matrix < 0) ] = 1  # Bi Down
	@. R[ (Q1_matrix > 0) & (Q2_matrix < 0) & (QT_matrix > 0) ] = 2  # Bi Up
	@. R[ (Q1_matrix > 0) & (Q2_matrix > 0) ] = 3                    # Uni Up
	
	# Palette
	hex_cols = ["#3e2723", "#e65100", "#ff9800", "#ff5722"]
	alphas   = [0.49,      0.70,      0.75,      0.49]
	my_cmap = cgrad([RGBA(parse(Colorant, c), a) for (c,a) in zip(hex_cols, alphas)], 
	                4, categorical=true)
	
	p_regime = heatmap(P_range, δ_range, R, 
	    color = my_cmap, 
	    colorbar = false,
	    clims = (-0.5, 3.5), 
	    levels = 4, 
	    xlims = (-1.02, -0.82), 
	    ylims = (0.0, 1.0),
	    xlabel = "P", 
	    ylabel = "δ",
	    title = "Flux Regimes & Trajectory",
	    framestyle = :box, 
	    fontfamily = "Times",
	    guidefontsize = 10,  
	    tickfontsize = 8,
	    margin = 10mm,       
	    size = (700, 500),
	    legend = :topright,
	    background_color_legend = RGBA(1,1,1,0.8)
	)
	
	# Regime boundaries
	contour!(p_regime, P_range, δ_range, QT_matrix, 
	    levels=[0], color=:black, linewidth=2, labels=false
	)
	
	# Overlay trajectory
	plot!(p_regime, P_fhn_sde, δ_fhn_sde, 
	    label = "CAF Trajectory", 
	    color = :white, 
	    alpha = 0.9, 
	    linewidth = 2.0
	)
	
	# Start point
	scatter!(p_regime, [P_fhn_sde[1]], [δ_fhn_sde[1]], 
	    label = "Start", 
	    color = :cyan, 
	    markershape = :star5, 
	    markersize = 10,
	    markerstrokecolor = :black,
	    markerstrokewidth = 1
	)
	
	p_regime
end

# ╔═╡ 70000000-0000-0000-0000-000000000001
md" # Time Series"

# ╔═╡ 70000000-0000-0000-0000-000000000002
begin
	p_P = plot(t_fhn_sde, P_fhn_sde,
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
	
	p_δ = plot(t_fhn_sde, δ_fhn_sde,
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

# ╔═╡ 75000000-0000-0000-0000-000000000001
md" # Observables"

# ╔═╡ 75000000-0000-0000-0000-000000000002
md" ## Analytical ($P,\delta$) → ($Q_1,Q_2$)"

# ╔═╡ 75000000-0000-0000-0000-000000000003
begin
	traj_fluxes_raw = fluxes_scalar.(P_fhn_sde, δ_fhn_sde, β_fixed, M_fixed)
	Q1_traj = first.(traj_fluxes_raw)
	Q2_traj = last.(traj_fluxes_raw)
	QT_traj = Q1_traj .+ Q2_traj
	
	time_axis = t_fhn_sde
	
	p_fluxes = plot(time_axis, Q1_traj, 
	    label = "Q1 (Core)", 
	    linewidth = 2, 
	    color = :blue,
	    xlabel = "Time (s)",
	    ylabel = "Dimensionless Flux",
	    title = "Flux Time Series Dynamics",
	    legend = :bottomright,
	    size = (700, 400),
	    framestyle = :box,
		fontfamily = "Times",
	)
	
	plot!(p_fluxes, time_axis, Q2_traj, 
	    label = "Q2 (Annulus)", 
	    linewidth = 2, 
	    color = :orange
	)
	
	plot!(p_fluxes, time_axis, QT_traj, 
	    label = "Q Total", 
	    linewidth = 2, 
	    color = :black, 
	    linestyle = :dash
	)
	
	hline!(p_fluxes, [0], color=:gray, label=false, lw=1)
	
	p_fluxes
end

# ╔═╡ 80000000-0000-0000-0000-000000000001
md" # Phase Portrait"

# ╔═╡ 80000000-0000-0000-0000-000000000002
begin
	p_phase = plot(P_fhn_sde, δ_fhn_sde,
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
	
	scatter!(p_phase, [P_fhn_sde[1]], [δ_fhn_sde[1]],
		label = "Start",
		color = :cyan,
		markershape = :star5,
		markersize = 10,
		markerstrokecolor = :black,
		markerstrokewidth = 1,
	)
	
	scatter!(p_phase, [P_fhn_sde[end]], [δ_fhn_sde[end]],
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
		sde_fields = Dict{Symbol,Any}()
		for fn in fieldnames(VolcanoSDEParams)
			sde_fields[fn] = getfield(theta.sde, fn)
		end
		sde_fields[Symbol(sweep_param)] = val
		
		theta_mod = VolcanoParams(
			sde = VolcanoSDEParams(; sde_fields...),
			obs = theta.obs,
			M = theta.M,
		)
		
		rng_sweep = Random.Xoshiro(42)
		res = LatentSDEBayes.simulate(
			rng_sweep, model, theta_mod, u0,
			(0.0, 100.0),
			dt_default;
			save_dt = saveat_default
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
- `VolcanoLatentModel` with correct CAF cubic drift and $\delta(1-\delta)$ slow dynamics
- `fluxes_scalar(P, δ, β, M)` → $(Q_1, Q_2)$ analytical flux mapping
- `state_view` bridge (zero-copy named access over raw storage)
- Forward simulation via `LatentSDEBayes.simulate`
- Flux regime heatmap with trajectory overlay
- Flux time series ($Q_1$, $Q_2$, $Q_T$)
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
# ╟─25000000-0000-0000-0000-000000000001
# ╠═25000000-0000-0000-0000-000000000002
# ╟─28000000-0000-0000-0000-000000000001
# ╠═28000000-0000-0000-0000-000000000002
# ╠═28000000-0000-0000-0000-000000000003
# ╟─30000000-0000-0000-0000-000000000001
# ╟─30000000-0000-0000-0000-000000000002
# ╟─30000000-0000-0000-0000-000000000003
# ╟─30000000-0000-0000-0000-000000000004
# ╟─35000000-0000-0000-0000-000000000001
# ╟─38000000-0000-0000-0000-000000000001
# ╠═38000000-0000-0000-0000-000000000002
# ╟─40000000-0000-0000-0000-000000000001
# ╠═40000000-0000-0000-0000-000000000002
# ╟─42000000-0000-0000-0000-000000000001
# ╠═42000000-0000-0000-0000-000000000002
# ╟─50000000-0000-0000-0000-000000000001
# ╠═50000000-0000-0000-0000-000000000002
# ╠═50000000-0000-0000-0000-000000000003
# ╟─60000000-0000-0000-0000-000000000001
# ╟─35000000-0000-0000-0000-000000000003
# ╟─35000000-0000-0000-0000-000000000002
# ╠═60000000-0000-0000-0000-000000000002
# ╟─70000000-0000-0000-0000-000000000001
# ╠═70000000-0000-0000-0000-000000000002
# ╟─75000000-0000-0000-0000-000000000001
# ╟─75000000-0000-0000-0000-000000000002
# ╠═75000000-0000-0000-0000-000000000003
# ╟─80000000-0000-0000-0000-000000000001
# ╠═80000000-0000-0000-0000-000000000002
# ╟─90000000-0000-0000-0000-000000000001
# ╟─90000000-0000-0000-0000-000000000002
# ╠═90000000-0000-0000-0000-000000000003
# ╟─a0000000-0000-0000-0000-000000000001
