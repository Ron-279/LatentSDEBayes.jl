### A Pluto.jl notebook ###
# v0.20.23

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

# ╔═╡ 10000000-0003-0000-0000-000000000001
begin
	import Pkg
	# Pkg.activate(joinpath(@__DIR__, "..", ".."))  # LatentSDEBayes.jl repo root
	Pkg.activate(@__DIR__)  # LatentSDEBayes.jl repo root
end

# ╔═╡ 10000000-0003-0000-0000-000000000002
using LatentSDEBayes, ComponentArrays, Random, Plots, PlutoUI, Distributions, Statistics, Colors, Plots.PlotMeasures; gr()

# ╔═╡ 10000000-0003-0000-0000-000000000004
include(joinpath(@__DIR__, "volcano_models.jl"))

# ╔═╡ 10000000-0003-0000-0000-000000000005
TableOfContents()

# ╔═╡ 20000000-0003-0000-0000-000000000001
md" # Likelihood Calculation (Notebook 3)"

# ╔═╡ 20000000-0003-0000-0000-000000000002
md"""
**Goal:** Use the **bootstrap particle filter** to estimate the marginal likelihood $\log \hat{p}(y_{1:T} \mid \theta)$, verify that the likelihood peaks at the true parameter values, and understand the PF diagnostics.

The particle filter is the computational engine that connects the latent SDE to the observations.  Since we can't integrate out the latent path analytically, we approximate the marginal likelihood using $N$ Monte Carlo samples (particles).
"""

# ╔═╡ 20100000-0003-0000-0000-000000000001
md"""
## How `pf_loglik` Works Inside the Package

The bootstrap particle filter estimates the marginal likelihood by running $N$ particles through the SDE in parallel:

```math
\log \hat{p}(y_{1:K} \mid \theta) = \sum_{k=1}^{K} \log \hat{Z}_k, \qquad \hat{Z}_k = \frac{1}{N}\sum_{i=1}^{N} w_k^{(i)}
```

At each observation time $t_k$, the filter performs four steps:

| Step | What happens | Hot-path cost |
|:-----|:-------------|:--------------|
| **1. Propagate** | EM stepper advances each particle from $t_{k-1}$ to $t_k$ | $N \times n_{\text{sub}}$ drift/diffusion calls |
| **2. Weight** | `loglik_step` scores each particle against data | $N$ flux computations + likelihood evaluations |
| **3. Normalize** | Compute $\hat{Z}_k$ and accumulate into total evidence | $O(N)$ log-sum-exp |
| **4. Resample** | Systematic resampling if ESS $< f \cdot N$ | $O(N)$ when triggered |
"""

# ╔═╡ 20100000-0003-0000-0000-000000000002
md"""
## Package Efficiency Features

The `pf_loglik` function is designed for the MCMC inner loop — it's called **thousands of times** during posterior sampling.  Key optimizations:

| Feature | Implementation | Benefit |
|:--------|:---------------|:--------|
| **Preallocated workspace** | `PFWorkspace{T,A,L,SW}` holds all buffers | Zero allocation per PF call |
| **Concrete type parameters** | `A = VolcanoObsState{Float64}`, `SW = Nothing` | No `Vector{Any}`, no runtime dispatch |
| **Zero-copy state views** | `state_view(x, layout) → ComponentArray` | Named access `u.P`, `u.delta` without copying |
| **`@inline` on hot functions** | `drift!`, `diffusion!`, `loglik_step` | Compiler can inline into the EM loop |
| **Deterministic RNG** | Per-thread `Xoshiro` seeded from master | Reproducible across runs |

The call signature:
```julia
pf_loglik(rng, model, obs_model, stepper, data, theta, u0, pf_cfg;
          obs_times=..., workspace=...) → Float64
```
"""

# ╔═╡ 30000000-0003-0000-0000-000000000001
md" # Generate Synthetic Data"

# ╔═╡ 30000000-0003-0000-0000-000000000002
md"""
We generate a truth trajectory and synthetic observations with known parameters.  Later we'll sweep parameters around these true values and verify the likelihood peaks there.
"""

# ╔═╡ 4fc78dcf-bf28-4a62-a8f7-3e6520f25ff4
md"""
## Understanding the Truth Setup

Before running the simulation, let's understand what each object is and where the parameters live.

### The Three Actors

| Object | Type | What it is |
|:-------|:-----|:-----------|
| `model = VolcanoLatentModel()` | **Empty struct** (singleton) | A dispatch tag — carries no data. Its *type* tells the package which `drift!`, `diffusion!`, `state_template` methods to call. Think of it as a label that says "use the volcano CAF equations." |
| `obs_model = VolcanoObsModel()` | **Empty struct** (singleton) | Same idea for observations — dispatches to the correct `loglik_step` and `init_obs_state`. |
| `theta_true = VolcanoParams{Float64}()` | **Nested `@kwdef` struct** | This is where *all* the numbers live. Every physical parameter has a name and a default value. |

So `VolcanoLatentModel` is not a constructor that builds a model with parameters — it's a **zero-size type tag**.  The parameters travel separately in `theta`, which is passed as an argument to `drift!`, `loglik_step`, etc.  This separation is deliberate: during MCMC, the model struct stays fixed while `theta` changes every iteration.

### Parameter Hierarchy

`theta_true` is a nested struct with two levels:
```
theta_true::VolcanoParams{Float64}
├── .sde::VolcanoSDEParams{Float64}     ← latent SDE parameters
│   ├── .beta        = 1.2              (β — viscosity ratio)
│   ├── .M           = 10.0             (M — viscosity parameter)
│   ├── .gamma       = 69.0             (γ — relaxation strength)
│   ├── .kappa       = 0.57             (κ — coupling gain)
│   ├── .I_ext       = 0.025            (I — external forcing)
│   ├── .epsilon     = 4.3              (ε — time-scale separation)
│   ├── .m           = 34.5             (m — sigmoid steepness)
│   ├── .sigma_P     = 0.0027           (σ_P — fast noise amplitude)
│   └── .sigma_delta = 0.005            (σ_δ — slow noise amplitude)
│
└── .obs::VolcanoObsParams{Float64}     ← observation model parameters
    ├── .lake_base    = 50.0            (H₀ — baseline lake level)
    ├── .lake_scale   = 9.0             (α_H — flux → height gain)
    ├── .lake_sigma   = 0.02            (σ_H — height noise)
    ├── .degas_scale  = 690.0           (α_D — drop → signal gain)
    ├── .degas_decay  = 0.23            (λ — memory leak rate)
    ├── .degas_thresh = 0.0001          (θ — deadband threshold)
    ├── .degas_sigma  = 0.001           (σ_D — degassing noise)
    └── .degas_nu     = 4.0             (ν — Student-t dof)
```

Access any parameter by dot-chaining: `theta_true.sde.gamma` → `69.0`, `theta_true.obs.lake_sigma` → `0.02`.

### Why `{Float64}` ?

The structs are **parametric**: `VolcanoSDEParams{T}` stores all fields as type `T`.  Writing `VolcanoParams{Float64}()` creates an instance with all defaults as 64-bit floats.  This same definition works with `Float32` for GPU, or `ForwardDiff.Dual` for automatic differentiation — the physics code doesn't change.

### Initial Conditions and Simulation

| Variable | Value | Meaning |
|:---------|:------|:--------|
| `u0 = ComponentArray(P=-0.9, delta=0.5)` | Named initial state | The SDE starts near the lower pressure branch with $\delta$ at midpoint |
| `tspan_sim = (0.0, 50.0)` | Time window | 50 non-dimensional time units |
| `dt_sim = 0.01` | Euler-Maruyama step | Internal integration step (not observation cadence) |
| `save_dt = 0.1` | Save cadence | One saved snapshot every 0.1 time units → ~500 observations |

### Inspecting Everything

To see all parameters before running, add a cell with:
```julia
println("=== SDE Parameters ===")
for fn in fieldnames(VolcanoSDEParams)
    println("  ", fn, " = ", getfield(theta_true.sde, fn))
end
println("\n=== Observation Parameters ===")
for fn in fieldnames(VolcanoObsParams)
    println("  ", fn, " = ", getfield(theta_true.obs, fn))
end
println("\n=== State template ===")
println("  ", LatentSDEBayes.state_template(model))
println("  Dimension: ", LatentSDEBayes.state_dim(model))
```
"""

# ╔═╡ 30000000-0003-0000-0000-000000000003
begin
	# Truth parameters
	theta_true = VolcanoParams{Float64}()
	model      = VolcanoLatentModel()
	obs_model  = VolcanoObsModel()
	
	# Simulation settings
	tspan_sim  = (0.0, 50.0)
	dt_sim     = 0.01
	save_dt    = 0.1
	P0, δ0     = -0.9, 0.5
	u0         = ComponentArray(P=P0, delta=δ0)
	
	# Forward simulation
	rng_sim    = Random.Xoshiro(42)
	result     = LatentSDEBayes.simulate(rng_sim, model, theta_true, u0, tspan_sim, dt_sim; save_dt=save_dt)
	P_truth    = LatentSDEBayes.get_component(result, model, :P)
	δ_truth    = LatentSDEBayes.get_component(result, model, :delta)
	t_truth    = result.t
	n_obs      = length(t_truth)
	
	# Compute fluxes along truth
	β_f = theta_true.sde.beta
	M_f = theta_true.sde.M
	fluxpairs  = fluxes_scalar.(P_truth, δ_truth, β_f, M_f)
	Q1_truth   = first.(fluxpairs)
	Q2_truth   = last.(fluxpairs)
	QT_truth   = Q1_truth .+ Q2_truth
	
	println("Truth trajectory: $n_obs observations, t ∈ [0, $(t_truth[end])]")
end

# ╔═╡ 2c39bfd7-51e5-4b41-bb5c-c2d75e3bd90e
begin
println("=== SDE Parameters ===")
for fn in fieldnames(VolcanoSDEParams)
    println("  ", fn, " = ", getfield(theta_true.sde, fn))
end
println("\n=== Observation Parameters ===")
for fn in fieldnames(VolcanoObsParams)
    println("  ", fn, " = ", getfield(theta_true.obs, fn))
end
println("\n=== State template ===")
println("  ", LatentSDEBayes.state_template(model))
println("  Dimension: ", LatentSDEBayes.state_dim(model))
end

# ╔═╡ 30000000-0003-0000-0000-000000000004
begin
	# Helper: leaky integrator for degassing
	function _compute_degas_nb3(Q2, n, thresh, decay, scale)
		μ = zeros(n)
		s = 0.0
		qp = 0.0
		for k in 1:n
			if k > 1
				drop  = qp - Q2[k]
				drive = max(0.0, drop - thresh)
				s = s * (1.0 - decay) + drive * scale
			end
			μ[k] = s
			qp = Q2[k]
		end
		return μ
	end
	
	# Generate synthetic observations matching the observation model
	rng_obs = Random.Xoshiro(789)
	obs_p   = theta_true.obs
	
	# Lake height: Gaussian noise
	μH_vec  = obs_p.lake_base .+ obs_p.lake_scale .* QT_truth
	yH_data = μH_vec .+ obs_p.lake_sigma .* randn(rng_obs, n_obs)
	
	# Degassing: leaky integrator + Student-t noise
	μD_vec = _compute_degas_nb3(Q2_truth, n_obs, obs_p.degas_thresh, obs_p.degas_decay, obs_p.degas_scale)
	
	# Student-t noise: sample via normal / chi-squared ratio
	z_noise = randn(rng_obs, n_obs)
	chi2    = [sum(randn(rng_obs, Int(obs_p.degas_nu)).^2) for _ in 1:n_obs]
	t_noise = z_noise ./ sqrt.(chi2 ./ obs_p.degas_nu)
	yD_data = μD_vec .+ obs_p.degas_sigma .* t_noise
	
	# Package as VolcanoObs vector
	data_vec = [VolcanoObs(yH_data[k], yD_data[k]) for k in 1:n_obs]
	obs_times_vec = collect(t_truth)
	
	println("Generated $(length(data_vec)) observations as Vector{VolcanoObs}")
end

# ╔═╡ 30000000-0003-0000-0000-000000000005
begin
	# Quick truth trajectory overview
	p_tr1 = plot(t_truth, P_truth,
		label = "P(t)", color = :steelblue, lw = 1.0,
		ylabel = "P", framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8, margin = 5mm,
		title = "Truth Trajectory (used to generate synthetic data)",
	)
	p_tr2 = plot(t_truth, δ_truth,
		label = "δ(t)", color = :red, lw = 1.0,
		ylabel = "δ", framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8, margin = 5mm,
	)
	p_tr3 = plot(t_truth, yH_data,
		label = "yH", color = :darkorange, lw = 0.5, alpha = 0.7,
		ylabel = "Height (m)", framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8, margin = 5mm,
	)
	p_tr4 = plot(t_truth, yD_data,
		label = "yD", color = :purple, lw = 0.5, alpha = 0.7,
		xlabel = "Time (s)", ylabel = "Degassing", framestyle = :box,
		fontfamily = "Times", guidefontsize = 10, tickfontsize = 8, margin = 5mm,
	)
	plot(p_tr1, p_tr2, p_tr3, p_tr4, layout = (4, 1), size = (700, 700), legend = :topright)
end

# ╔═╡ 40000000-0003-0000-0000-000000000001
md"""
# Single Likelihood Evaluation

First, let's evaluate the particle filter likelihood at the **true** parameter values to establish a baseline.
"""

# ╔═╡ 40000000-0003-0000-0000-000000000002
md"**Particles (N):** $(@bind N_pf Slider(50:50:2000, default=500, show_value=true))"

# ╔═╡ 40000000-0003-0000-0000-000000000012
md"**ESS fraction:** $(@bind ess_frac Slider(0.1:0.05:0.9, default=0.5, show_value=true))"

# ╔═╡ 40000000-0003-0000-0000-000000000032
stepper = EMStepper(dt_sim)

# ╔═╡ 40000000-0003-0000-0000-000000000003
begin
	pf_cfg  = PFConfig(N=N_pf, ess_frac=ess_frac)
	
	# Single evaluation at truth
	rng_pf  = Random.Xoshiro(1)
	logL_true = pf_loglik(rng_pf, model, obs_model, stepper, data_vec, theta_true, u0, pf_cfg;
		obs_times = obs_times_vec)
	
	println("log p̂(y | θ_true) = $(round(logL_true, sigdigits=6))")
	println("Per-step average:   $(round(logL_true / n_obs, sigdigits=4))")
end

# ╔═╡ 40000000-0003-0000-0000-000000000004
md"""
### Reproducibility Check

The particle filter is stochastic — different random seeds give different estimates.  Let's check the variance across seeds:
"""

# ╔═╡ 40000000-0003-0000-0000-000000000005
begin
	n_seeds = 10
	ll_seeds = [pf_loglik(Random.Xoshiro(s), model, obs_model, stepper, data_vec, theta_true, u0, pf_cfg;
		obs_times = obs_times_vec) for s in 1:n_seeds]
	
	println("$n_seeds seeds with N=$N_pf particles:")
	println("  Mean:  $(round(mean(ll_seeds), sigdigits=6))")
	println("  Std:   $(round(std(ll_seeds), sigdigits=4))")
	println("  Range: [$(round(minimum(ll_seeds), sigdigits=5)), $(round(maximum(ll_seeds), sigdigits=5))]")
end

# ╔═╡ 50000000-0003-0000-0000-000000000001
md"""
# Parameter Profiling

The key verification: **does the likelihood peak at the true parameter value?**

We sweep a single SDE parameter across a range while keeping all others at their true values.  If the observation model and particle filter are correct, the likelihood should be maximized near the truth.
"""

# ╔═╡ 50000000-0003-0000-0000-000000000002
md"**Parameter to sweep:** $(@bind sweep_name Select([\"gamma\", \"kappa\", \"I_ext\", \"epsilon\", \"sigma_P\", \"sigma_delta\"], default=\"gamma\"))"

# ╔═╡ 50000000-0003-0000-0000-000000000012
md"**Number of sweep points:** $(@bind n_sweep Slider(5:1:30, default=12, show_value=true))"

# ╔═╡ 50000000-0003-0000-0000-000000000022
md"**Particles per evaluation:** $(@bind N_sweep Slider(100:100:2000, default=300, show_value=true))"

# ╔═╡ 50000000-0003-0000-0000-000000000003
begin
	# Define sweep ranges for each parameter
	sweep_ranges = Dict(
		"gamma"       => (40.0, 95.0),
		"kappa"       => (0.2, 1.0),
		"I_ext"       => (-0.05, 0.1),
		"epsilon"     => (1.0, 8.0),
		"sigma_P"     => (0.0005, 0.005),
		"sigma_delta" => (0.001, 0.01),
	)
	
	true_vals = Dict(
		"gamma"       => theta_true.sde.gamma,
		"kappa"       => theta_true.sde.kappa,
		"I_ext"       => theta_true.sde.I_ext,
		"epsilon"     => theta_true.sde.epsilon,
		"sigma_P"     => theta_true.sde.sigma_P,
		"sigma_delta" => theta_true.sde.sigma_delta,
	)
	
	# Greek / LaTeX labels for nice plot titles
	param_labels = Dict(
		"gamma"       => "γ",
		"kappa"       => "κ",
		"I_ext"       => "I_ext",
		"epsilon"     => "ε",
		"sigma_P"     => "σ_P",
		"sigma_delta" => "σ_δ",
	)
	
	lo, hi = sweep_ranges[sweep_name]
	true_val = true_vals[sweep_name]
	sweep_vals = range(lo, hi, length=n_sweep)
	
	println("Sweeping :$(sweep_name) from $lo to $hi ($n_sweep points)")
	println("True value: $true_val")
end

# ╔═╡ 50000000-0003-0000-0000-000000000004
begin
	function _sweep_param(sweep_vals, sweep_name, theta_true, model, obs_model, stepper, data_vec, u0, obs_times_vec, N_sweep, n_obs)
		cfg = PFConfig(N=N_sweep, ess_frac=0.3)
		ll = zeros(length(sweep_vals))
		for (i, val) in enumerate(sweep_vals)
			sde_fields = Dict{Symbol,Any}()
			for fn in fieldnames(VolcanoSDEParams)
				sde_fields[fn] = getfield(theta_true.sde, fn)
			end
			sde_fields[Symbol(sweep_name)] = val
			theta_mod = VolcanoParams(sde = VolcanoSDEParams(; sde_fields...), obs = theta_true.obs)
			rng_sw = Random.Xoshiro(1)
			ll[i] = pf_loglik(rng_sw, model, obs_model, stepper, data_vec, theta_mod, u0, cfg; obs_times = obs_times_vec)
			pct = round(100*i/length(sweep_vals), digits=0)
			println("  [$pct%] $(sweep_name) = $(round(val, sigdigits=4))  →  logL/step = $(round(ll[i]/n_obs, digits=4))")
		end
		return ll
	end
	
	ll_sweep = _sweep_param(sweep_vals, sweep_name, theta_true, model, obs_model, stepper, data_vec, u0, obs_times_vec, N_sweep, n_obs)
end

# ╔═╡ 50000000-0003-0000-0000-000000000005
begin
	# Find MLE
	mle_idx = argmax(ll_sweep)
	mle_val = sweep_vals[mle_idx]
	plabel  = param_labels[sweep_name]
	
	p_profile = plot(collect(sweep_vals), ll_sweep ./ n_obs,
		label = "log L / step",
		marker = :circle,
		markersize = 4,
		linewidth = 2,
		color = :steelblue,
		xlabel = plabel,
		ylabel = "Log-Likelihood per Step",
		title = "Likelihood Profile for $(plabel) (N=$N_sweep, n=$n_sweep)",
		framestyle = :box,
		fontfamily = "Times",
		guidefontsize = 11,
		tickfontsize = 9,
		size = (700, 400),
		margin = 5mm,
		legend = :topright,
		background_color_legend = RGBA(1,1,1,0.85),
	)
	
	vline!(p_profile, [true_val],
		label = "True $(plabel) = $(round(true_val, sigdigits=4))",
		color = :red, lw = 2.5, ls = :dash)
	vline!(p_profile, [mle_val],
		label = "MLE $(plabel) = $(round(mle_val, sigdigits=4))",
		color = :green, lw = 2, ls = :dot)
	
	p_profile
end

# ╔═╡ 50000000-0003-0000-0000-000000000006
md"""
### Interpretation

If the likelihood profile peaks **at or near** the red dashed line (true value), the observation model + particle filter pipeline is working correctly.  The green dotted line shows the maximum likelihood estimate (MLE) from the sweep — with enough particles and sweep resolution, this should converge to the truth.

Discrepancies can arise from:
- **Too few particles** — high variance in the PF estimate masks the true peak
- **Too few sweep points** — the grid is too coarse to resolve the peak
- **Parameter identifiability** — some parameters may have flat likelihood surfaces (e.g., $\sigma_\delta$ vs. $\epsilon$)
"""

# ╔═╡ 60000000-0003-0000-0000-000000000001
md"""
# PF Diagnostics: ESS and Per-Step Evidence

To understand the particle filter's behavior, we run a **diagnostic PF loop** that tracks ESS, per-step evidence $\log \hat{Z}_k$, and resampling events at the true parameters.
"""

# ╔═╡ 60000000-0003-0000-0000-000000000002
begin
	# Manual PF loop with diagnostics
	N_diag    = N_pf
	d         = LatentSDEBayes.state_dim(model)
	layout_d  = LatentSDEBayes.state_layout(LatentSDEBayes.state_template(model))
	pf_cfg_diag = PFConfig(N=N_diag, ess_frac=ess_frac)
	
	# Allocate workspace (fully typed — no Vector{Any})
	ws = LatentSDEBayes.allocate_pf_workspace(model, obs_model, stepper, theta_true, u0, pf_cfg_diag)
	
	function _run_diagnostic_pf(ws, model, obs_model, stepper, data_vec, theta_true, u0, obs_times_vec, ess_frac, N_diag, n_obs)
		d = LatentSDEBayes.state_dim(model)
		X = zeros(Float64, d, N_diag)
		obs0 = LatentSDEBayes.init_obs_state(obs_model, theta_true)
		aux  = fill(obs0, N_diag)
		u0v  = collect(Float64, u0)
		for i in 1:N_diag
			X[:, i] .= u0v
		end
		fill!(ws.logw, -log(Float64(N_diag)))
		
		rng = Random.Xoshiro(42)
		LatentSDEBayes.seed_thread_rngs!(ws.rng_per_thread, rand(rng, UInt64))
		
		ess_trace     = zeros(n_obs)
		logZ_trace    = zeros(n_obs)
		resample_mask = falses(n_obs)
		logZ_total    = 0.0
		t_prev        = 0.0
		thread_rng    = ws.rng_per_thread[1]
		
		for k in 1:n_obs
			t_k    = obs_times_vec[k]
			dt_obs = t_k - t_prev
			
			for i in 1:N_diag
				LatentSDEBayes.propagate!(stepper, view(X, :, i), model, theta_true, t_prev, dt_obs, thread_rng, ws)
			end
			for i in 1:N_diag
				u_named = LatentSDEBayes.state_view(view(X, :, i), ws.layout)
				ll, new_aux = LatentSDEBayes.loglik_step(obs_model, data_vec[k], u_named, theta_true, aux[i])
				ws.logw[i] += ll
				aux[i] = new_aux
			end
			
			logZ_k = LatentSDEBayes.normalize_logweights!(ws)
			logZ_total += logZ_k
			logZ_trace[k] = logZ_k
			
			ess_k = LatentSDEBayes.compute_ess(ws)
			ess_trace[k] = ess_k
			
			if ess_k < ess_frac * N_diag
				LatentSDEBayes.systematic_resample!(rng, ws, X, aux)
				resample_mask[k] = true
			end
			t_prev = t_k
		end
		return ess_trace, logZ_trace, resample_mask, logZ_total
	end
	
	ess_trace, logZ_trace, resample_mask, logZ_total = _run_diagnostic_pf(
		ws, model, obs_model, stepper, data_vec, theta_true, u0, obs_times_vec, ess_frac, N_diag, n_obs)
	
	n_resamples = sum(resample_mask)
	println("Diagnostic PF run (N=$N_diag):")
	println("  Total logL: $(round(logZ_total, sigdigits=6))")
	println("  Per-step:   $(round(logZ_total/n_obs, sigdigits=4))")
	println("  ESS mean:   $(round(mean(ess_trace), sigdigits=4))")
	println("  ESS min:    $(round(minimum(ess_trace), sigdigits=4))")
	println("  Resamples:  $n_resamples / $n_obs ($(round(100*n_resamples/n_obs, digits=1))%)")
end

# ╔═╡ 60000000-0003-0000-0000-000000000003
begin
	# ESS trace plot
	p_ess = plot(t_truth, ess_trace,
		label = "ESS", color = :steelblue, linewidth = 0.8,
		ylabel = "Effective Sample Size",
		title = "PF Diagnostics (N=$N_diag)",
		framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8, margin = 5mm,
		legend = :topright,
	)
	hline!(p_ess, [ess_frac * N_diag],
		label = "Threshold = $(round(Int, ess_frac * N_diag))",
		color = :red, lw = 1.5, ls = :dash)
	
	# Mark resampling events as light vertical lines
	resample_times = t_truth[resample_mask]
	if !isempty(resample_times)
		vline!(p_ess, resample_times, label = false, color = :red, alpha = 0.12, lw = 0.5)
	end
	
	# Per-step evidence plot
	p_logz = plot(t_truth, logZ_trace,
		label = "log Ẑₖ", color = :darkorange, linewidth = 0.6,
		xlabel = "Time (s)", ylabel = "log Ẑₖ (per-step evidence)",
		framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8, margin = 5mm,
		legend = :topright,
	)
	hline!(p_logz, [mean(logZ_trace)],
		label = "Mean = $(round(mean(logZ_trace), digits=3))",
		color = :black, lw = 1.5, ls = :dash)
	
	plot(p_ess, p_logz, layout = (2, 1), size = (700, 500))
end

# ╔═╡ 60000000-0003-0000-0000-000000000004
md"""
### Reading the Diagnostics

- **ESS trace** (top): When ESS drops below the red threshold, systematic resampling is triggered (light red vertical lines).  Frequent resampling near the threshold indicates adequate $N$.  If ESS consistently collapses to 1–2, increase $N$.
- **Per-step evidence** (bottom): $\log \hat{Z}_k$ should fluctuate around a stable mean.  Large negative spikes indicate time steps where the observations are surprising given the particles — these are the moments where the filter "works hardest" and particle diversity matters most.

A healthy filter shows ESS oscillating between the threshold and $N$, with evidence values that don't trend downward over time.
"""

# ╔═╡ 70000000-0003-0000-0000-000000000001
md"""
# Particle Count Convergence

How does the likelihood estimate converge as we increase $N$?  We test several values with multiple seeds to measure both **bias** and **variance**:
"""

# ╔═╡ 70000000-0003-0000-0000-000000000002
begin
	Ns_test = [50, 100, 200, 500, 1000]
	n_reps  = 5
	
	function _convergence_test(Ns, n_reps, model, obs_model, stepper, data_vec, theta_true, u0, obs_times_vec, n_obs)
		ll = zeros(length(Ns), n_reps)
		for (j, Nval) in enumerate(Ns)
			cfg = PFConfig(N=Nval, ess_frac=0.5)
			for r in 1:n_reps
				rng = Random.Xoshiro(r)
				ll[j, r] = pf_loglik(rng, model, obs_model, stepper, data_vec, theta_true, u0, cfg; obs_times = obs_times_vec)
			end
			μ = round(mean(ll[j, :]) / n_obs, digits=4)
			σ = round(std(ll[j, :]) / n_obs, digits=5)
			println("N=$(lpad(Nval,5)):  mean ll/step = $μ,  std = $σ")
		end
		return ll
	end
	
	ll_conv = _convergence_test(Ns_test, n_reps, model, obs_model, stepper, data_vec, theta_true, u0, obs_times_vec, n_obs)
end

# ╔═╡ 70000000-0003-0000-0000-000000000003
begin
	ll_means = vec(mean(ll_conv, dims=2)) ./ n_obs
	ll_stds  = vec(std(ll_conv, dims=2)) ./ n_obs
	
	p_conv = plot(Ns_test, ll_means,
		ribbon = ll_stds,
		fillalpha = 0.25,
		marker = :circle,
		markersize = 5,
		linewidth = 2,
		color = :steelblue,
		xlabel = "Number of Particles (N)",
		ylabel = "Log-Likelihood per Step",
		title = "PF Convergence: Mean ± Std over $n_reps seeds",
		xscale = :log10,
		framestyle = :box,
		fontfamily = "Times",
		guidefontsize = 11,
		tickfontsize = 9,
		size = (700, 400),
		margin = 5mm,
		legend = false,
	)
	
	# Annotate with variance values
	for (j, Nval) in enumerate(Ns_test)
		annotate!(p_conv, Nval, ll_means[j] + ll_stds[j] + 0.02,
			text("σ=$(round(ll_stds[j], sigdigits=2))", 7, :steelblue, :center))
	end
	
	p_conv
end

# ╔═╡ 70000000-0003-0000-0000-000000000004
md"""
### Interpreting Convergence

- The **mean** converges to the true marginal likelihood as $N \to \infty$
- The **standard deviation** (shaded band) shrinks as $\sim 1/\sqrt{N}$
- For **parameter profiling** (comparing likelihoods at different $\theta$), $N = 200\text{–}500$ is usually sufficient
- For **PMMH sampling** (where PF variance wastes Metropolis proposals), $N = 500\text{–}2000$ is better
- The bootstrap PF has a **negative bias** at small $N$ — this is expected (Jensen's inequality applied to the log)
"""

# ╔═╡ 80000000-0003-0000-0000-000000000001
md"""
# Multi-Parameter Profile Grid

To check **joint identifiability**, we sweep two parameters simultaneously and plot the 2D likelihood surface:
"""

# ╔═╡ 80000000-0003-0000-0000-000000000002
md"**Axis 1:** $(@bind grid_par1 Select([\"gamma\", \"kappa\", \"epsilon\", \"sigma_P\"], default=\"gamma\"))"

# ╔═╡ 80000000-0003-0000-0000-000000000012
md"**Axis 2:** $(@bind grid_par2 Select([\"gamma\", \"kappa\", \"epsilon\", \"sigma_P\"], default=\"kappa\"))"

# ╔═╡ 80000000-0003-0000-0000-000000000022
md"**Grid size:** $(@bind grid_n Slider(5:1:15, default=8, show_value=true))"

# ╔═╡ 80000000-0003-0000-0000-000000000003
begin
	lo1, hi1 = sweep_ranges[grid_par1]
	lo2, hi2 = sweep_ranges[grid_par2]
	grid_v1  = range(lo1, hi1, length=grid_n)
	grid_v2  = range(lo2, hi2, length=grid_n)
	ll_grid  = zeros(grid_n, grid_n)
	
	pf_cfg_grid = PFConfig(N=200, ess_frac=0.3)
	
	function _eval_grid(grid_v1, grid_v2, par1, par2, theta_true, model, obs_model, stepper, data_vec, u0, obs_times_vec, cfg)
		n1, n2 = length(grid_v1), length(grid_v2)
		ll = zeros(n2, n1)
		for (i, v1) in enumerate(grid_v1)
			for (j, v2) in enumerate(grid_v2)
				sde_flds = Dict{Symbol,Any}()
				for fn in fieldnames(VolcanoSDEParams)
					sde_flds[fn] = getfield(theta_true.sde, fn)
				end
				sde_flds[Symbol(par1)] = v1
				sde_flds[Symbol(par2)] = v2
				theta_g = VolcanoParams(sde = VolcanoSDEParams(; sde_flds...), obs = theta_true.obs)
				rng_g = Random.Xoshiro(1)
				ll[j, i] = pf_loglik(rng_g, model, obs_model, stepper, data_vec, theta_g, u0, cfg; obs_times = obs_times_vec)
			end
			println("  Column $i / $n1 done")
		end
		return ll
	end
	
	ll_grid = _eval_grid(grid_v1, grid_v2, grid_par1, grid_par2, theta_true, model, obs_model, stepper, data_vec, u0, obs_times_vec, pf_cfg_grid)
end

# ╔═╡ 80000000-0003-0000-0000-000000000004
begin
	lab1 = param_labels[grid_par1]
	lab2 = param_labels[grid_par2]
	tv1  = true_vals[grid_par1]
	tv2  = true_vals[grid_par2]
	
	p_grid = heatmap(collect(grid_v1), collect(grid_v2), ll_grid ./ n_obs,
		xlabel = lab1,
		ylabel = lab2,
		title = "2D Likelihood Surface: $(lab1) × $(lab2)",
		color = :viridis,
		colorbar_title = "log L / step",
		framestyle = :box,
		fontfamily = "Times",
		guidefontsize = 11,
		tickfontsize = 9,
		size = (600, 500),
		margin = 5mm,
	)
	
	scatter!(p_grid, [tv1], [tv2],
		marker = :star5, markersize = 12, markercolor = :red,
		markerstrokecolor = :white, markerstrokewidth = 1.5,
		label = "True ($(round(tv1, sigdigits=3)), $(round(tv2, sigdigits=3)))",
	)
	
	p_grid
end

# ╔═╡ 80000000-0003-0000-0000-000000000005
md"""
The red star marks the true parameter values.  A well-identified parameter pair shows a clear peak (bright region) centered on the star.  Elongated ridges indicate parameter correlations — e.g., $\gamma$ and $\kappa$ may trade off against each other.
"""

# ╔═╡ a0000000-0003-0000-0000-000000000001
md"""
# Next Steps

✅ **What works now:**
- `pf_loglik` evaluates the marginal likelihood via bootstrap particle filter
- 1D likelihood profiles peak at true parameter values
- 2D likelihood surfaces reveal parameter correlations and identifiability
- ESS diagnostics identify when the filter needs more particles
- Convergence study shows variance reduction with increasing $N$

📋 **Notebook 4** will add:
- **PMMH** (Particle Marginal Metropolis–Hastings) for full posterior sampling
- `CompiledSpec` with `@generated` pack/unpack in the MCMC loop
- Chain diagnostics: trace plots, acceptance rate, ESS per parameter, convergence assessment
"""

# ╔═╡ Cell order:
# ╠═10000000-0003-0000-0000-000000000001
# ╠═10000000-0003-0000-0000-000000000002
# ╠═10000000-0003-0000-0000-000000000004
# ╠═10000000-0003-0000-0000-000000000005
# ╟─20000000-0003-0000-0000-000000000001
# ╟─20000000-0003-0000-0000-000000000002
# ╟─20100000-0003-0000-0000-000000000001
# ╟─20100000-0003-0000-0000-000000000002
# ╟─30000000-0003-0000-0000-000000000001
# ╟─30000000-0003-0000-0000-000000000002
# ╟─4fc78dcf-bf28-4a62-a8f7-3e6520f25ff4
# ╠═2c39bfd7-51e5-4b41-bb5c-c2d75e3bd90e
# ╠═30000000-0003-0000-0000-000000000003
# ╠═30000000-0003-0000-0000-000000000004
# ╠═30000000-0003-0000-0000-000000000005
# ╟─40000000-0003-0000-0000-000000000001
# ╟─40000000-0003-0000-0000-000000000002
# ╟─40000000-0003-0000-0000-000000000012
# ╠═40000000-0003-0000-0000-000000000032
# ╠═40000000-0003-0000-0000-000000000003
# ╟─40000000-0003-0000-0000-000000000004
# ╠═40000000-0003-0000-0000-000000000005
# ╟─50000000-0003-0000-0000-000000000001
# ╟─50000000-0003-0000-0000-000000000002
# ╟─50000000-0003-0000-0000-000000000012
# ╟─50000000-0003-0000-0000-000000000022
# ╠═50000000-0003-0000-0000-000000000003
# ╠═50000000-0003-0000-0000-000000000004
# ╠═50000000-0003-0000-0000-000000000005
# ╟─50000000-0003-0000-0000-000000000006
# ╟─60000000-0003-0000-0000-000000000001
# ╠═60000000-0003-0000-0000-000000000002
# ╠═60000000-0003-0000-0000-000000000003
# ╟─60000000-0003-0000-0000-000000000004
# ╟─70000000-0003-0000-0000-000000000001
# ╠═70000000-0003-0000-0000-000000000002
# ╠═70000000-0003-0000-0000-000000000003
# ╟─70000000-0003-0000-0000-000000000004
# ╟─80000000-0003-0000-0000-000000000001
# ╟─80000000-0003-0000-0000-000000000002
# ╟─80000000-0003-0000-0000-000000000012
# ╟─80000000-0003-0000-0000-000000000022
# ╠═80000000-0003-0000-0000-000000000003
# ╠═80000000-0003-0000-0000-000000000004
# ╟─80000000-0003-0000-0000-000000000005
# ╟─a0000000-0003-0000-0000-000000000001
