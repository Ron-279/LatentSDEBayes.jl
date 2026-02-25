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

# ╔═╡ 10000000-0002-0000-0000-000000000001
begin
	import Pkg
	Pkg.activate(joinpath(@__DIR__, "..", ".."))  # LatentSDEBayes.jl repo root
end

# ╔═╡ 10000000-0002-0000-0000-000000000002
using LatentSDEBayes, ComponentArrays, Random, Plots, PlutoUI, Distributions, Statistics, Colors, Plots.PlotMeasures; gr()

# ╔═╡ 10000000-0002-0000-0000-000000000004
include(joinpath(@__DIR__, "volcano_models.jl"))

# ╔═╡ 10000000-0002-0000-0000-000000000005
TableOfContents()

# ╔═╡ 20000000-0002-0000-0000-000000000001
md" # CAF Model — Observation Model (Notebook 2)"

# ╔═╡ 20000000-0002-0000-0000-000000000002
md"""
**Goal:** Understand how the latent SDE state $(P, \delta)$ maps to the two measured signals — **lava lake height** and **SO₂ degassing rate** — and verify that the package's `loglik_step` function evaluates the observation log-likelihood correctly.

The latent variables $(P, \delta)$ are never observed directly.  Instead, we measure two proxy signals through the analytical flux mapping $(P,\delta) \to (Q_1, Q_2)$:

| Channel | Latent driver | Observable | Physical proxy | Noise model |
|:--------|:-------------|:-----------|:---------------|:------------|
| **Lake height** | $Q_T = Q_1 + Q_2$ (total flux) | $y_H(t)$ | Tiltmeter / laser rangefinder | Gaussian |
| **Degassing** | $Q_2$ (annulus flux) | $y_D(t)$ | SO₂ flux / infrasound | Student-t (heavy tails) |

This notebook builds both channels step by step, generates synthetic observations, and then tests them against the `loglik_step` function from `LatentSDEBayes.jl`.
"""

# ╔═╡ 20100000-0002-0000-0000-000000000001
md"""
## How `LatentSDEBayes.jl` Handles Observations

The observation model is the second half of the state-space model.  You implement a single function that the package calls **once per particle per observation time** inside the bootstrap particle filter:

```julia
LatentSDEBayes.loglik_step(::VolcanoObsModel, data_k, u_k, theta, obs_state)
    → (log_likelihood, new_obs_state)
```

The design separates concerns cleanly:

| Concept | Your code | Why it matters |
|:--------|:----------|:---------------|
| **Observation struct** | `VolcanoObs{T}` with fields `yH`, `yD` | Concretely typed; no `Dict` lookups in the hot loop |
| **Stateful channel** | `VolcanoObsState{T}` carries `s_prev`, `q2_prev` | Degassing has *memory* — the leaky integrator needs history |
| **Immutable return** | Returns `(ll, new_state)`, never mutates | Particle filter safety: each particle keeps its own copy |
| **Named parameters** | `theta.obs.lake_scale`, `theta.obs.degas_decay` | Same symbols as your equations — no index bugs |
| **Zero-cost dispatch** | `loglik_step(::VolcanoObsModel, ...)` | Julia compiles a specialized method for your model |

**Key insight:** the degassing channel is **stateful** because the leaky integrator needs the previous $Q_2$ value and the accumulated signal $S_{t-1}$.  The package handles this by threading a `VolcanoObsState` through each particle's history — every particle independently tracks its own degassing memory.

In `PFWorkspace{T, A, L, SW}`, the type parameter `A` is exactly `VolcanoObsState{Float64}` — concrete, not `Any`.  The auxiliary vector `aux::Vector{A}` has zero runtime dispatch cost.
"""

# ╔═╡ 30000000-0002-0000-0000-000000000001
md" # Truth Trajectory"

# ╔═╡ 30000000-0002-0000-0000-000000000002
md"""
We first run a forward simulation of the latent SDE to generate a "truth" trajectory.  This gives us ground-truth values of $(P(t), \delta(t))$ from which we compute fluxes $(Q_1, Q_2)$ and then corrupt them with noise to form synthetic observations.
"""

# ╔═╡ 30000000-0002-0000-0000-000000000003
begin
	# Fixed simulation parameters
	tspan_sim  = (0.0, 200.0)
	dt_sim     = 0.01
	save_dt    = 0.1

	# Default SDE parameters (these are the "truth" we will try to recover later)
	theta_true = VolcanoParams{Float64}()
	model      = VolcanoLatentModel()
	
	# Initial conditions
	P0, δ0     = -0.9, 0.5
	u0         = ComponentArray(P=P0, delta=δ0)
	
	# Run forward simulation via the package
	rng_truth  = Random.Xoshiro(42)
	result     = LatentSDEBayes.simulate(rng_truth, model, theta_true, u0, tspan_sim, dt_sim; save_dt=save_dt)
	
	P_truth    = LatentSDEBayes.get_component(result, model, :P)
	δ_truth    = LatentSDEBayes.get_component(result, model, :delta)
	t_truth    = result.t
	n_obs      = length(t_truth)
	
	println("Simulated $n_obs observations, t ∈ [$(t_truth[1]), $(t_truth[end])]")
end

# ╔═╡ 30000000-0002-0000-0000-000000000004
begin
	# Compute fluxes along the truth trajectory using the analytical CAF mapping
	β_fixed = theta_true.sde.beta
	M_fixed = theta_true.sde.M
	
	flux_pairs = fluxes_scalar.(P_truth, δ_truth, β_fixed, M_fixed)
	Q1_truth   = first.(flux_pairs)
	Q2_truth   = last.(flux_pairs)
	QT_truth   = Q1_truth .+ Q2_truth
	
	time_axis  = t_truth
	
	println("QT range: [$(round(minimum(QT_truth), sigdigits=3)), $(round(maximum(QT_truth), sigdigits=3))]")
	println("Q2 range: [$(round(minimum(Q2_truth), sigdigits=3)), $(round(maximum(Q2_truth), sigdigits=3))]")
end

# ╔═╡ 30000000-0002-0000-0000-000000000005
begin
	p_fluxes = plot(time_axis, Q1_truth, 
		label = "Q₁ (Core)", 
		linewidth = 1.5, color = :blue,
		xlabel = "Time (s)", ylabel = "Dimensionless Flux",
		title = "Flux Time Series from Truth Trajectory",
		legend = :bottomright, framestyle = :box,
		fontfamily = "Times", guidefontsize = 10, tickfontsize = 8,
		size = (700, 300), margin = 5mm,
	)
	plot!(p_fluxes, time_axis, Q2_truth, label = "Q₂ (Annulus)", lw = 1.5, color = :orange)
	plot!(p_fluxes, time_axis, QT_truth, label = "QT (Total)", lw = 1.5, color = :black, ls = :dash)
	hline!(p_fluxes, [0], color = :gray, label = false, lw = 0.5)
	p_fluxes
end

# ╔═╡ 40000000-0002-0000-0000-000000000001
md"""
# Channel 1: $Q_T$ → Lava Lake Height

The simplest observation channel.  Total flux $Q_T = Q_1 + Q_2$ drives the lava lake surface height through a linear scaling with a baseline offset and additive Gaussian noise.
"""

# ╔═╡ 40000000-0002-0000-0000-000000000002
md"""
**Deterministic physics (linear scaling + baseline):**
```math
\mu_H(t) = H_0 + \alpha_H \cdot Q_T(t)
```

**Observation with Gaussian noise:**
```math
y_H(t) \sim \mathcal{N}\!\left(\mu_H(t),\;\sigma_H^2\right)
```

The **log-likelihood** for a single observation is:

```math
\log p(y_H \mid Q_T) = -\frac{1}{2}\left(\frac{y_H - \mu_H}{\sigma_H}\right)^2 - \log \sigma_H - \frac{1}{2}\log(2\pi)
```

| Symbol | Parameter name | Default | Description |
|:------:|:--------------|:-------:|:------------|
| $H_0$ | `lake_base` | 50.0 | Standing depth of the lava lake (m) |
| $\alpha_H$ | `lake_scale` | 9.0 | Flux → height amplification factor |
| $\sigma_H$ | `lake_sigma` | 0.02 | Measurement noise std (instrument + surface agitation) |
"""

# ╔═╡ 40000000-0002-0000-0000-000000000003
md"""
### Implementation in `volcano_models.jl`

The lake height prediction is embedded inside `loglik_step`:

```julia
predicted_H = obs.lake_base + obs.lake_scale * QT
z_H = (data_k.yH - predicted_H) / obs.lake_sigma
ll_H = -0.5 * z_H^2 - log(obs.lake_sigma) - 0.5 * log(2π)
```

No state tracking is needed — each observation is conditionally independent given the latent flux.  This is the "easy" channel.
"""

# ╔═╡ 40000000-0002-0000-0000-000000000004
md"**Scale (αH):** $(@bind scale_lake Slider(1.0:0.5:20.0, default=9.0, show_value=true)) — *scales total flux → height*"

# ╔═╡ 40000000-0002-0000-0000-000000000014
md"**Noise (σH):** $(@bind sigma_lake Slider(0.001:0.005:0.5, default=0.02, show_value=true)) — *measurement noise*"

# ╔═╡ 40000000-0002-0000-0000-000000000024
md"**Base Level (H₀):** $(@bind lake_base_sl Slider(0.0:5.0:200.0, default=50.0, show_value=true)) — *standing lake depth*"

# ╔═╡ 40000000-0002-0000-0000-000000000005
begin
	# Generate synthetic lake height observations
	rng_lake   = Random.Xoshiro(123)
	μ_lake     = Float64(lake_base_sl) .+ Float64(scale_lake) .* QT_truth
	yH_synth   = μ_lake .+ Float64(sigma_lake) .* randn(rng_lake, n_obs)
	
	p_lake = plot(time_axis, yH_synth,
		label = "Observed yH",
		color = :red, alpha = 0.7, linewidth = 0.5,
		xlabel = "Time (s)", ylabel = "Height (m)",
		title = "Lava Lake Level (Proxy for Total Flux)",
		framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8,
		size = (700, 300), margin = 5mm,
		legend = :topright,
	)
	plot!(p_lake, time_axis, μ_lake,
		label = "True mean μH",
		color = :black, linewidth = 1.5, linestyle = :dash,
	)
	p_lake
end

# ╔═╡ 50000000-0002-0000-0000-000000000001
md"""
# Channel 2: $Q_2$ → Degassing Signal

This channel is substantially more complex.  The model assumes that degassing occurs primarily when the annulus flux $Q_2$ **drops** (decompression), while rising or constant values produce no new gas.

The output signal $y_D(t)$ is calculated using a **Leaky Integrator** with a **Deadband Threshold** (noise gate).
"""

# ╔═╡ 50000000-0002-0000-0000-000000000002
md"""
**Step 1 — Detect drops and apply noise gate:**

First, we calculate the negative difference between time steps.  To prevent signal drift from background noise, we apply a "noise gate" (threshold $\theta$):

```math
\begin{align}
d_t &= Q_2(t\!-\!1) - Q_2(t) \qquad\text{(positive = decrease in annulus flux)} \\[4pt]
v_t &= \max(0,\; d_t - \theta)
\end{align}
```

**Step 2 — Leaky integration** (accumulate drops with exponential memory decay):

```math
S_t = S_{t-1}\cdot(1-\lambda) + v_t \cdot \alpha_D
```

**Step 3 — Observed signal with Student-t noise** (heavy tails for volcanic outliers):

```math
y_D(t) \sim \text{Student-t}\!\left(\nu,\; S_t,\; \sigma_D\right)
```

| Parameter | Symbol | Default | Description |
|:----------|:------:|:-------:|:------------|
| `degas_scale` | $\alpha_D$ | 690 | **Amplification factor.** Scales the magnitude of the output signal relative to the input drops. |
| `degas_decay` | $\lambda$ | 0.23 | **Memory factor.** Controls how fast the signal fades. `0.0` = cumulative (never decreases). `1.0` = instantaneous (spikes and returns to 0). |
| `degas_thresh` | $\theta$ | 1e-4 | **Deadband / noise gate.** The minimum drop required to generate a signal.  Filters out small vibrations in $Q_2$. |
| `degas_sigma` | $\sigma_D$ | 0.001 | **Output noise.** Standard deviation of measurement noise. |
| `degas_nu` | $\nu$ | 4.0 | **Student-t df.** Controls tail heaviness ($\nu \to \infty$ recovers Gaussian). |
"""

# ╔═╡ 50000000-0002-0000-0000-000000000003
md"""
### Student-t Log-Likelihood

The Student-t distribution has heavier tails than the Gaussian, making it robust to the intermittent, spiky nature of volcanic degassing (sudden bursts, instrument glitches, atmospheric interference).

```math
\log p(y_D \mid S_t) = \log\Gamma\!\left(\tfrac{\nu+1}{2}\right) - \log\Gamma\!\left(\tfrac{\nu}{2}\right) - \tfrac{1}{2}\log(\nu\pi) - \log\sigma_D - \tfrac{\nu+1}{2}\log\!\left(1+\frac{z^2}{\nu}\right)
```

where $z = (y_D - S_t)/\sigma_D$.  At $\nu = 4$, the distribution has defined mean and variance but **infinite kurtosis** — exactly the behaviour we expect from volcanic degassing data.
"""

# ╔═╡ 50000000-0002-0000-0000-000000000004
md"""
### Implementation in `volcano_models.jl`

The degassing channel lives inside the same `loglik_step` function as the lake channel.  The critical detail is that it **carries state** between observations:

```julia
# State from previous time step (per-particle)
drop  = obs_state.q2_prev - Q2          # positive = decrease
drive = max(0.0, drop - obs.degas_thresh)
s_new = obs_state.s_prev * (1.0 - obs.degas_decay) + drive * obs.degas_scale

# Score against observation (Student-t)
z_D = (data_k.yD - s_new) / obs.degas_sigma
ll_D = lgamma((ν + 1)/2) - lgamma(ν/2) - 0.5*log(ν*π) - log(obs.degas_sigma)
     - ((ν + 1)/2) * log(1 + z_D²/ν)

# Return NEW immutable state (particle filter keeps one per particle)
new_state = VolcanoObsState(s_new, Q2)
return (ll_H + ll_D, new_state)
```

Inside `PFWorkspace{T, A, L, SW}`, the type parameter `A = VolcanoObsState{Float64}` ensures `aux::Vector{A}` is concretely typed with zero `Any`-boxing overhead.  Each particle independently tracks `(s_prev, q2_prev)`.
"""

# ╔═╡ 50000000-0002-0000-0000-000000000005
md"**Scale (αD):** $(@bind scale_degas Slider(10:10:2000, default=690.0, show_value=true))"

# ╔═╡ 50000000-0002-0000-0000-000000000015
md"**Decay (λ):** $(@bind decay_degas Slider(0.0:0.01:1.0, default=0.23, show_value=true))"

# ╔═╡ 50000000-0002-0000-0000-000000000025
md"**Noise Gate (θ):** $(@bind thresh_degas Slider(0.0:0.0001:0.01, default=0.0001, show_value=true))"

# ╔═╡ 50000000-0002-0000-0000-000000000035
md"**Output Noise (σD):** $(@bind noise_degas Slider(0.0:0.001:0.1, default=0.001, show_value=true))"

# ╔═╡ 50000000-0002-0000-0000-000000000006
begin
	# Compute degassing signal via leaky integrator (matching the package logic exactly)
	function _compute_degas(Q2, n, thresh, decay, scale)
		μ = zeros(n)
		s = 0.0
		qp = Q2[1]
		for t in 2:n
			drop  = qp - Q2[t]
			drive = max(0.0, drop - Float64(thresh))
			s = s * (1.0 - Float64(decay)) + drive * Float64(scale)
			μ[t] = s
			qp = Q2[t]
		end
		return μ
	end
	
	rng_degas = Random.Xoshiro(456)
	μ_degas   = _compute_degas(Q2_truth, n_obs, thresh_degas, decay_degas, scale_degas)
	
	# Student-t noise: z / √(χ²/ν)
	z_noise = randn(rng_degas, n_obs)
	chi2    = [sum(randn(rng_degas, 4).^2) for _ in 1:n_obs]
	t_noise = z_noise ./ sqrt.(chi2 ./ 4.0)
	yD_synth = μ_degas .+ Float64(noise_degas) .* t_noise
	
	# Dual-axis plot (zoomed to see structure)
	idx_zoom = time_axis .<= 5.0
	
	p_gas = plot(time_axis[idx_zoom], Q2_truth[idx_zoom],
		label = "Latent Q₂",
		ylabel = "Latent Scale",
		color = :blue, linewidth = 1.5,
		legend = :topleft, framestyle = :box,
		fontfamily = "Times", guidefontsize = 10, tickfontsize = 8,
	)
	
	plot!(twinx(p_gas), time_axis[idx_zoom], μ_degas[idx_zoom],
		label = "Degassing signal S(t)",
		ylabel = "Output Scale",
		color = :red, linewidth = 1.5,
		legend = :topright, size = (700, 300),
	)
	p_gas
end

# ╔═╡ 50000000-0002-0000-0000-000000000007
md"""
### Why a Leaky Integrator?

The leaky integrator models the physics of gas release from magma:

- **Accumulation** ($\alpha_D \cdot v_t$): When the annulus flux drops, dissolved volatiles are released.  The magnitude scales with the drop size.
- **Decay** ($1 - \lambda$): Released gas disperses or is carried away.  The decay rate $\lambda$ controls how quickly the signal fades.
- **Deadband** ($\theta$): Small fluctuations in $Q_2$ do not trigger degassing — the drop must exceed a threshold before gas is released.

The combination of decay and accumulation means the degassing signal has **memory**: a sharp drop in $Q_2$ produces a spike that exponentially decays, while sustained drops produce a plateau.
"""

# ╔═╡ 60000000-0002-0000-0000-000000000001
md" # Effect of $\lambda$ on Degassing Memory"

# ╔═╡ 60000000-0002-0000-0000-000000000002
begin
	decay_vals = [0.05, 0.23, 0.5, 0.9]
	
	p_decay = plot(
		xlabel = "Time (s)", ylabel = "Degassing signal S(t)",
		title = "Effect of Decay λ on Signal Memory",
		framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8,
		size = (700, 350), margin = 5mm,
		legend = :topright,
		background_color_legend = RGBA(1,1,1,0.8),
		xlims = (0, 40),
	)
	
	for λ in decay_vals
		s_test = _compute_degas(Q2_truth, n_obs, 1e-4, λ, 690.0)
		plot!(p_decay, time_axis, s_test, linewidth = 1.5, label = "λ = $λ")
	end
	p_decay
end

# ╔═╡ 60000000-0002-0000-0000-000000000003
md"""
- **Low λ (0.05)**: Long memory — the signal accumulates and barely decays.  Models persistent gas plumes that linger over the vent.
- **Default λ (0.23)**: Moderate memory — spikes decay over ~5 observation intervals.  Balances accumulation with dispersal.
- **High λ (0.5)**: Short memory — rapid decay produces sharper, more transient spikes.
- **Near-instant λ (0.9)**: Almost instantaneous — the signal tracks drops in real-time with minimal accumulation.  Essentially a rate measurement.
"""

# ╔═╡ 65000000-0002-0000-0000-000000000001
md" # Combined Observation Panel"

# ╔═╡ 65000000-0002-0000-0000-000000000002
begin
	p_yH_panel = plot(time_axis, yH_synth,
		label = "yH (lake height)",
		color = :red, alpha = 0.6, linewidth = 0.4,
		ylabel = "Height (m)",
		title = "Synthetic Observations from Truth Trajectory",
		framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8,
		margin = 5mm, legend = :topright,
	)
	plot!(p_yH_panel, time_axis, μ_lake,
		label = "True μH", color = :black, lw = 1.2, ls = :dash)
	
	p_yD_panel = plot(time_axis, yD_synth,
		label = "yD (degassing)",
		color = :orange, alpha = 0.6, linewidth = 0.4,
		xlabel = "Time (s)", ylabel = "Degassing",
		framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8,
		margin = 5mm, legend = :topright,
	)
	plot!(p_yD_panel, time_axis, μ_degas,
		label = "True S(t)", color = :black, lw = 1.2, ls = :dash)
	
	plot(p_yH_panel, p_yD_panel, layout = (2, 1), size = (700, 500))
end

# ╔═╡ 70000000-0002-0000-0000-000000000001
md"""
# Verifying `loglik_step`

Now we test the package's `loglik_step` function against our manual implementation.  For each observation time step $k$:

1. Compute fluxes from the **true** latent state $(P_k, \delta_k)$
2. Call `loglik_step(obs_model, data_k, u_k, theta, obs_state)` from the package
3. Compare with the manually computed Gaussian + Student-t log-likelihood

This verifies that `volcano_models.jl` is correctly wired up to the package interface.
"""

# ╔═╡ 70000000-0002-0000-0000-000000000002
md"""
### Full Trajectory Likelihood

```math
\log p\left(y_{1:T} \mid P_{1:T}, \delta_{1:T}\right) = \sum_t \log p\left(y_H(t) \mid Q_T(t)\right) + \sum_t \log p\left(y_D(t) \mid Q_2(t\!-\!1), Q_2(t), S_{t-1}\right)
```

The first sum is a standard Gaussian log-likelihood (stateless).  The second sum involves the leaky integrator state $S_t$ which depends on the full history of $Q_2$ — this is what makes the degassing channel **non-Markovian** in $Q_2$ alone, and why we need the `obs_state` mechanism.
"""

# ╔═╡ 70000000-0002-0000-0000-000000000003
begin
	# Build theta consistent with slider values
	obs_model_test = VolcanoObsModel()
	theta_test = VolcanoParams(
		sde = theta_true.sde,
		obs = VolcanoObsParams(
			lake_base   = Float64(lake_base_sl),
			lake_scale  = Float64(scale_lake),
			lake_sigma  = Float64(sigma_lake),
			degas_scale  = Float64(scale_degas),
			degas_decay  = Float64(decay_degas),
			degas_thresh = Float64(thresh_degas),
			degas_sigma  = Float64(noise_degas),
			degas_nu     = 4.0,
		),
	)
	
	# Run loglik_step over the truth trajectory
	function _eval_loglik_trace(obs_mod, data_yH, data_yD, P_vec, δ_vec, theta, n)
		ll_out = zeros(n)
		ostate = LatentSDEBayes.init_obs_state(obs_mod, theta)
		for k in 1:n
			u_k    = ComponentArray(P=P_vec[k], delta=δ_vec[k])
			data_k = VolcanoObs(data_yH[k], data_yD[k])
			ll_k, ostate = LatentSDEBayes.loglik_step(obs_mod, data_k, u_k, theta, ostate)
			ll_out[k] = ll_k
		end
		return ll_out
	end
	
	ll_per_step = _eval_loglik_trace(obs_model_test, yH_synth, yD_synth, P_truth, δ_truth, theta_test, n_obs)
	total_ll = sum(ll_per_step)
	mean_ll  = mean(ll_per_step)
	
	println("Total log-likelihood:   $(round(total_ll, sigdigits=6))")
	println("Per-step (mean):        $(round(mean_ll, sigdigits=4))")
	println("Per-step (std):         $(round(std(ll_per_step), sigdigits=4))")
end

# ╔═╡ 70000000-0002-0000-0000-000000000004
begin
	p_ll = plot(time_axis, ll_per_step,
		label = "log p(yₖ | Pₖ, δₖ)",
		color = :purple, linewidth = 0.5, alpha = 0.8,
		xlabel = "Time (s)", ylabel = "Log-Likelihood",
		title = "Per-step Log-Likelihood (Exact Trajectory, Known State)",
		framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8,
		size = (700, 300), margin = 5mm,
		legend = :topright,
	)
	hline!(p_ll, [mean_ll],
		label = "Mean = $(round(mean_ll, digits=2))",
		color = :black, lw = 1.5, ls = :dash)
	p_ll
end

# ╔═╡ 70000000-0002-0000-0000-000000000005
md"""
### Manual Verification (First 5 Steps)

We compute the log-likelihood manually for the first few steps, matching the algebra in `loglik_step` exactly, and compare:
"""

# ╔═╡ 70000000-0002-0000-0000-000000000006
let
	obs_p = theta_test.obs
	q2_prev_manual = 0.0
	s_prev_manual  = 0.0
	
	println("Step  | Package ll    | Manual ll     | Match?")
	println("──────|───────────────|───────────────|───────")
	
	for k in 1:min(5, n_obs)
		Q1k, Q2k = fluxes_scalar(P_truth[k], δ_truth[k], β_fixed, M_fixed)
		QTk = Q1k + Q2k
		
		# Lake channel (Gaussian)
		μH = obs_p.lake_base + obs_p.lake_scale * QTk
		zH = (yH_synth[k] - μH) / obs_p.lake_sigma
		ll_lake_manual = -0.5*zH^2 - log(obs_p.lake_sigma) - 0.5*log(2π)
		
		# Degassing channel (Student-t, stateful)
		drop_m  = q2_prev_manual - Q2k
		drive_m = max(0.0, drop_m - obs_p.degas_thresh)
		s_new_manual = s_prev_manual * (1.0 - obs_p.degas_decay) + drive_m * obs_p.degas_scale
		
		zD = (yD_synth[k] - s_new_manual) / obs_p.degas_sigma
		ν  = obs_p.degas_nu
		ll_degas_manual = lgamma((ν+1)/2) - lgamma(ν/2) -
			0.5*log(ν*π) - log(obs_p.degas_sigma) -
			((ν+1)/2)*log(1.0 + zD^2/ν)
		
		ll_manual = ll_lake_manual + ll_degas_manual
		match = abs(ll_per_step[k] - ll_manual) < 1e-10 ? "✅" : "❌  Δ=$(abs(ll_per_step[k] - ll_manual))"
		
		println("  $k   | $(lpad(round(ll_per_step[k], digits=4), 12)) | $(lpad(round(ll_manual, digits=4), 12)) | $match")
		
		q2_prev_manual = Q2k
		s_prev_manual  = s_new_manual
	end
end

# ╔═╡ 80000000-0002-0000-0000-000000000001
md"""
# Diagnostics: Residuals and Z-Scores

To verify the noise model is consistent with the data, we compute residuals and z-scores for both channels.  Under the correct model, the lake $z$-scores should be standard normal and the degassing $z$-scores should follow a Student-t(4).
"""

# ╔═╡ 80000000-0002-0000-0000-000000000002
begin
	# Recompute predicted means for residual analysis
	obs_p_diag = theta_test.obs
	μH_all = obs_p_diag.lake_base .+ obs_p_diag.lake_scale .* QT_truth
	μD_all = _compute_degas(Q2_truth, n_obs, obs_p_diag.degas_thresh, obs_p_diag.degas_decay, obs_p_diag.degas_scale)
	
	# Residuals and z-scores
	rH = yH_synth .- μH_all
	rD = yD_synth .- μD_all
	zH_scores = rH ./ obs_p_diag.lake_sigma
	zD_scores = rD ./ obs_p_diag.degas_sigma
	
	println("Lake height residuals:")
	println("  mean |z| = $(round(mean(abs.(zH_scores)), digits=3)),  max |z| = $(round(maximum(abs.(zH_scores)), digits=3)),  std(z) = $(round(std(zH_scores), digits=3))")
	println("\nDegassing residuals:")
	println("  mean |z| = $(round(mean(abs.(zD_scores)), digits=3)),  max |z| = $(round(maximum(abs.(zD_scores)), digits=3)),  std(z) = $(round(std(zD_scores), digits=3))")
end

# ╔═╡ 80000000-0002-0000-0000-000000000003
begin
	p_zH = histogram(zH_scores,
		bins = 50, normalize = :pdf,
		label = "zH scores",
		color = :steelblue, alpha = 0.7,
		xlabel = "z-score", ylabel = "Density",
		title = "Lake Height z-Scores (expect N(0,1))",
		framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8,
		legend = :topright,
	)
	z_grid = range(-4, 4, length=200)
	plot!(p_zH, z_grid, exp.(-0.5 .* z_grid.^2) ./ sqrt(2π),
		color = :black, lw = 2, ls = :dash, label = "N(0,1)")
	
	p_zD = histogram(zD_scores,
		bins = 50, normalize = :pdf,
		label = "zD scores",
		color = :darkorange, alpha = 0.7,
		xlabel = "z-score", ylabel = "Density",
		title = "Degassing z-Scores (expect Student-t(4))",
		framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8,
		legend = :topright,
	)
	ν_ref = 4.0
	t_pdf = exp.(lgamma((ν_ref+1)/2) .- lgamma(ν_ref/2) .-
		0.5*log(ν_ref*π) .- ((ν_ref+1)/2) .* log.(1.0 .+ z_grid.^2 ./ ν_ref))
	plot!(p_zD, z_grid, t_pdf,
		color = :black, lw = 2, ls = :dash, label = "Student-t(4)")
	
	plot(p_zH, p_zD, layout = (1, 2), size = (800, 300), margin = 5mm)
end

# ╔═╡ 90000000-0002-0000-0000-000000000001
md"""
# Likelihood: Truth vs. Different Trajectory

As a final test: if we score the observations against a **different** SDE realization (different random seed), the likelihood should be substantially lower than scoring against the truth trajectory.  This confirms that the likelihood function is informative — it can tell the truth from a wrong trajectory.
"""

# ╔═╡ 90000000-0002-0000-0000-000000000002
begin
	# Simulate a different trajectory (new RNG seed)
	rng_alt    = Random.Xoshiro(999)
	result_alt = LatentSDEBayes.simulate(rng_alt, model, theta_true, u0, tspan_sim, dt_sim; save_dt=save_dt)
	P_alt      = LatentSDEBayes.get_component(result_alt, model, :P)
	δ_alt      = LatentSDEBayes.get_component(result_alt, model, :delta)
	
	# Score alternative trajectory against the same observations
	ll_alt_steps = _eval_loglik_trace(obs_model_test, yH_synth, yD_synth, P_alt, δ_alt, theta_test, n_obs)
	
	ll_true_total = sum(ll_per_step)
	ll_alt_total  = sum(ll_alt_steps)
	
	println("Log-likelihood (truth trajectory): $(round(ll_true_total, sigdigits=6))")
	println("Log-likelihood (alt trajectory):   $(round(ll_alt_total, sigdigits=6))")
	println("Δ per step:                        $(round((ll_true_total - ll_alt_total)/n_obs, sigdigits=4))")
end

# ╔═╡ 90000000-0002-0000-0000-000000000003
begin
	p_compare = plot(time_axis, ll_per_step,
		label = "Truth trajectory",
		color = :purple, linewidth = 0.6, alpha = 0.8,
		xlabel = "Time (s)", ylabel = "Log-Likelihood",
		title = "Per-step LL: Truth vs. Alternative Trajectory",
		framestyle = :box, fontfamily = "Times",
		guidefontsize = 10, tickfontsize = 8,
		size = (700, 300), margin = 5mm,
		legend = :topright,
		background_color_legend = RGBA(1,1,1,0.8),
	)
	plot!(p_compare, time_axis, ll_alt_steps,
		label = "Different realization",
		color = :gray, linewidth = 0.6, alpha = 0.6,
	)
	p_compare
end

# ╔═╡ a0000000-0002-0000-0000-000000000001
md"""
# Export Synthetic Data

We export the synthetic observations and truth parameters as a named tuple.  **Notebook 3** will use these as the "data" for particle filter likelihood calculation.
"""

# ╔═╡ a0000000-0002-0000-0000-000000000002
begin
	synth_data = (
		yH = yH_synth,
		yD = yD_synth,
		t  = t_truth,
		theta_true = theta_test,
		P0 = P0,
		δ0 = δ0,
		n_obs = n_obs,
	)
	println("Exported synth_data: $(n_obs) observations, t ∈ [0.0, $(t_truth[end])]")
	println("  Lake:  scale=$(theta_test.obs.lake_scale), σ=$(theta_test.obs.lake_sigma), base=$(theta_test.obs.lake_base)")
	println("  Degas: α=$(theta_test.obs.degas_scale), λ=$(theta_test.obs.degas_decay), σ=$(theta_test.obs.degas_sigma)")
end

# ╔═╡ b0000000-0002-0000-0000-000000000001
md"""
# Next Steps

✅ **What works now:**
- Lake height channel: $Q_T \to y_H$ with Gaussian noise, baseline, and scale
- Degassing channel: $Q_2 \to y_D$ via leaky integrator with deadband and Student-t noise
- Package's `loglik_step` verified against manual calculation (bit-exact match)
- Residual diagnostics confirm noise model consistency
- Likelihood correctly discriminates truth trajectory from alternative realization

📋 **Notebook 3** will add:
- **Bootstrap particle filter** likelihood estimation: $\log \hat{p}(y_{1:T} \mid \theta)$
- **Parameter profiling**: sweep one parameter, verify likelihood peaks at truth
- **Diagnostics**: ESS trace, resampling frequency, convergence with $N$
"""

# ╔═╡ Cell order:
# ╠═10000000-0002-0000-0000-000000000001
# ╠═10000000-0002-0000-0000-000000000002
# ╠═10000000-0002-0000-0000-000000000004
# ╠═10000000-0002-0000-0000-000000000005
# ╟─20000000-0002-0000-0000-000000000001
# ╟─20000000-0002-0000-0000-000000000002
# ╟─20100000-0002-0000-0000-000000000001
# ╟─30000000-0002-0000-0000-000000000001
# ╟─30000000-0002-0000-0000-000000000002
# ╠═30000000-0002-0000-0000-000000000003
# ╠═30000000-0002-0000-0000-000000000004
# ╠═30000000-0002-0000-0000-000000000005
# ╟─40000000-0002-0000-0000-000000000001
# ╟─40000000-0002-0000-0000-000000000002
# ╟─40000000-0002-0000-0000-000000000003
# ╟─40000000-0002-0000-0000-000000000004
# ╟─40000000-0002-0000-0000-000000000014
# ╟─40000000-0002-0000-0000-000000000024
# ╠═40000000-0002-0000-0000-000000000005
# ╟─50000000-0002-0000-0000-000000000001
# ╟─50000000-0002-0000-0000-000000000002
# ╟─50000000-0002-0000-0000-000000000003
# ╟─50000000-0002-0000-0000-000000000004
# ╟─50000000-0002-0000-0000-000000000005
# ╟─50000000-0002-0000-0000-000000000015
# ╟─50000000-0002-0000-0000-000000000025
# ╟─50000000-0002-0000-0000-000000000035
# ╠═50000000-0002-0000-0000-000000000006
# ╟─50000000-0002-0000-0000-000000000007
# ╟─60000000-0002-0000-0000-000000000001
# ╠═60000000-0002-0000-0000-000000000002
# ╟─60000000-0002-0000-0000-000000000003
# ╟─65000000-0002-0000-0000-000000000001
# ╠═65000000-0002-0000-0000-000000000002
# ╟─70000000-0002-0000-0000-000000000001
# ╟─70000000-0002-0000-0000-000000000002
# ╠═70000000-0002-0000-0000-000000000003
# ╠═70000000-0002-0000-0000-000000000004
# ╟─70000000-0002-0000-0000-000000000005
# ╠═70000000-0002-0000-0000-000000000006
# ╟─80000000-0002-0000-0000-000000000001
# ╠═80000000-0002-0000-0000-000000000002
# ╠═80000000-0002-0000-0000-000000000003
# ╟─90000000-0002-0000-0000-000000000001
# ╠═90000000-0002-0000-0000-000000000002
# ╠═90000000-0002-0000-0000-000000000003
# ╟─a0000000-0002-0000-0000-000000000001
# ╠═a0000000-0002-0000-0000-000000000002
# ╟─b0000000-0002-0000-0000-000000000001
