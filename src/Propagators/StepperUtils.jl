# =========================================================
#  Propagators/StepperUtils.jl — Shared stepper utilities
# =========================================================

"""
    compute_nsub(dt_stepper, dt_obs) → Int

Number of substeps to cover observation interval `dt_obs` with step size `dt_stepper`.
"""
function compute_nsub(dt_stepper::Float64, dt_obs::Float64)
    return max(1, round(Int, dt_obs / dt_stepper))
end

export compute_nsub
