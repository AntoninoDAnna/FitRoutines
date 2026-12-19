const wpmT  = Union{Dict{Int64,Vector{Float64}}, Dict{String,Vector{Float64}}}

@doc raw"""
    FitOptions(; kwargs...)

Options shared by every fitting routine ([`fit_routine`](@ref), `fit_routine_prior`, [`fit_scan`](@ref),
[`find_first`](@ref), [`find_all`](@ref)). Each of these functions accepts the options either as keyword arguments,
which are forwarded to `FitOptions(; kwargs...)`, or as a `FitOptions` object passed as the last positional argument.
An unknown keyword raises an error.

# Keyword parameters

  - `wpm::wpmT`: window parameter used by ADerrors to compute the errors. Default to `Dict{Int64,Vector{Float64}}()`.
           It is used both when computing the error of the data and when computing the covariance matrix through `cov_func`.
           It accepts a dictionary with ensemble id as keys (either `String` or `Int64`) and `Vector{Float64}` as value.
           See also ADerrors documentation.

  - `corr::Bool`: flag used to generate `W` when not given. Default to `true`. If `false`, `W = [1/y.err^2 for y in ydata]`.
                  If `true` the covariance matrix of the data is used to compute `W` as `W = inv(Symmetric(C))`.

  - `W::AbstractArray`: Weight matrix/vector. If `W` is a `Vector` the fit is performed uncorrelated, otherwise is correlated.
                                 Default to `Vector{Float64}()`. If it is empty, one is constructed based on `corr`.
                                 In a combined fit it can also be a vector with one matrix per model.

  - `guess`: Initial guess for the fit parameters. Default to `nothing`, meaning `fill(0.5, npar)`.
             If `xdata isa Vector{uwreal}`, the mean values of `xdata` are used as guess for the auxiliary `q_i` parameters.

  - `logfile`: handle to a logfile. If `devnull` (default), no log is written. It can be an `IO` or a custom log structure that
               overloads `print()` and `println()`. When a log is written, `uwerr` is called on the fit parameters with the
               default `wpm`; do not rely on this: call `uwerr.(fit.par, wpm)` yourself whenever you need the errors.

  - `pval_matrix`: matrix whose spectrum defines the generalized ``\chi^2`` distribution used for the p-value and ``\chi^2_{\rm exp}``.
                   Either `K_matrix()` (default) or `nu_matrix(Ctol)`.

  - `pval_method`: method used to compute the p-value from that spectrum. Either `IMHOF()` (default) or `MonteCarlo([rng,] [nmc])`.

  - `C::AbstractArray`: covariance matrix of the data. Default to `Matrix{Float64}(undef, 0, 0)`.
                                 If empty, it is computed with `cov_func`. It is used to compute `W` when `corr = true`,
                                 and to compute `pval` and `chiexp`. In a combined fit it can also be a vector with one matrix per model.

  - `cov_func::Function`: function used to compute the covariance matrix, called as `cov_func(ydata, wpm)`. Default to `cov`.

  - `warn_on_error::Bool`: Default to `false`. If `true`, the numerical errors listed below are converted into warnings
                           and the fit continues; if `false`, they are thrown as a [`NumericalError`](@ref).
                           Errors that can be converted:
      - Significantly negative eigenvalues in ``K`` or ``\nu`` when computing `pval` and `chiexp` (flag `NEG_EIGENVALUES`).
        The negative eigenvalues are set to zero.

    Independently of `warn_on_error`, some numerical problems are never thrown and are always reported as warnings:
      - ``\chi^2 > 0`` but all data directions were declared noise-free, so ``\chi^2_{\rm exp} = 0`` and the returned
        `pval = 1.0` is not meaningful (flag `ALL_NOISE_FREE`).

    Every warning (including the errors turned into warnings) is written to `logfile`, and the first occurrence of each kind
    in the session is also printed on `stdout`. They are recorded as a [`FitErrors`](@ref) flag in `fit.fit_errors`,
    which is present only if at least one occurred; use [`has_issues`](@ref) and [`issues`](@ref) to inspect them.
  - `do_pval::Bool`: Default to `true`. If `true`, computes the pvalue. If `false`, it skips the pvalue calculation, while it computes the `chiexp`, moreover, the return `pval` will be set to `-1.0`.

# Example
```julia
opts = FitOptions(corr = false, wpm = Dict("ens" => [-1.0, 2.0, -1.0, -1.0]))
fit_routine(model, x, y, 2, opts)                     # reuse the same options
fit_routine(model, x, y, 2; corr = false, wpm = ...)  # equivalent
```
"""
Base.@kwdef struct FitOptions{WT<:AbstractArray,
                              G<:Union{Nothing,AbstractVector{Float64}},
                              L, PM, PV,
                              CT<:AbstractArray,
                              F<:Function}
    wpm::wpmT       = Dict{Int64,Vector{Float64}}()
    corr::Bool      = true
    W::WT           = Vector{Float64}()
    guess::G        = nothing
    logfile::L      = devnull
    pval_matrix::PM = K_matrix()
    pval_method::PV = IMHOF()
    C::CT           = Matrix{Float64}(undef, 0, 0)
    cov_func::F     = cov
    warn_on_error::Bool = false
    do_pval::Bool = true
end

"""
    with(opts::FitOptions; kwargs...)

Return a copy of `opts` with the fields in `kwargs` replaced.
"""
function with(opts::FitOptions; kwargs...)
    names = fieldnames(FitOptions)
    current = NamedTuple{names}(map(n -> getfield(opts, n), names))
    return FitOptions(; merge(current, values(kwargs))...)
end

"""
    get_guess(opts::FitOptions, npar)

Initial guess stored in `opts`, or `fill(0.5, npar)` if none was given.
"""
function get_guess(opts::FitOptions, npar::Int64)
    isnothing(opts.guess) && return fill(0.5, npar)
    length(opts.guess) == npar ||
        throw(ArgumentError("guess has $(length(opts.guess)) entries, but the fit has $npar parameters"))
    return opts.guess
end
