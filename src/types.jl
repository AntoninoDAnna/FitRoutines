struct FitRes{NT<:Union{NamedTuple,Nothing}}
    par::Union{Vector{uwreal},Missing}
    pval::Float64
    chi2::Float64
    chiexp::Float64
    extra::NT
    function FitRes(;par=[], pval = 0.0, chi2 = 0.0, chiexp = 0.0, extra...)
        isempty(extra) && return new{Nothing}(par,pval,chi2,chiexp,nothing)
        E = (;extra...)
        new{typeof(E)}(par,pval,chi2,chiexp,(;extra...))
    end
end

import Base.iterate

function Base.iterate(f::FitRes{NT}, state=1) where NT<:NamedTuple
    state == 1 && (return (:par => f.par), state+1)
    state == 2 && (return (:pval => f.pval),state+1)
    state == 3 && (return (:chi2 => f.chi2),state+1)
    state == 4 && (return (:chiexp => f.chiexp),state+1)
    idx = state-4
    idx > length(f.extra) && return nothing
    return (keys(f.extra)[idx] => f.extra[idx]),state+1
end

function Base.iterate(f::FitRes{Nothing}, state=1)
    state == 1 && (return (:par => f.par), state+1)
    state == 2 && (return (:pval => f.pval),state+1)
    state == 3 && (return (:chi2 => f.chi2),state+1)
    state == 4 && (return (:chiexp => f.chiexp),state+1)
    return nothing
end

import Base.getproperty

function Base.getproperty(v::FitRes{<:NamedTuple{names,types}}, name::Symbol) where {names, types}
    (name in names) && return getfield(v.extra, name)
    getfield(v,name)
end

import Base: print
function __print_minimum_fit__(io::IO,f::FitRes{NT}) where NT <:Union{Nothing,NamedTuple}
    if ismissing(f.par)
        print(io, "Failed fit: No parameter is available")
        return
    end
    println(io, "Fit with $length(f.par) parameters: ")
    for (i,p) in enumerate(f.par)
        println(io,"\tp_",i-1,"=\t",p)
    end
    println(io,"\tpval =\t",f.pval)
    println(io,"\tchi^2=\t",f.chi2,"\tchi^2_exp=",f.chiexp)
    print(io,"\tchi^2/chi_exp  = ",f.chi2/f.chiexp)
end

function __get_fit_filter(;k...)
    # FitRes{Nothing}: only the core fields (par, pval, chi2, chiexp) can be matched
    filter(f::FitRes{Nothing}) =
        all(hasfield(FitRes, key) && getfield(f, key) == val for (key, val) in k)
    # FitRes{<:NamedTuple}: core fields and the entries of `extra`
    filter(f::FitRes{<:NamedTuple}) =
        all((hasfield(FitRes, key) || haskey(f.extra, key)) && getproperty(f, key) == val for (key, val) in k)
    return filter
end

function findfirst_fit_from_scan(scan::AbstractVector{<:FitRes};k...)
    F =  __get_fit_filter(;k...)
    idx = findfirst(F,scan)
    isnothing(idx) || return scan[idx]
    error("[findfirst_fit_from_scan]: fit not found")
end

function findall_fit_from_scan(scan::AbstractVector{<:FitRes};k...)
    F =  __get_fit_filter(;k...)
    aux =  findall(F,scan)
    return scan[aux]
end


Base.print(io::IO, f::FitRes{Nothing}) = __print_minimum_fit__(io,f)

function Base.print(io::IO,f::FitRes{NT}) where NT<:NamedTuple
    __print_minimum_fit__(io,f)
    ismissing(f.par) && return
    for k in keys(f.extra)
        println(io)
        print(io,"\t",k,"=\t",getfield(f.extra,k))
    end
    nothing
end

function Base.show(io::IO, m::MIME"text/plain",fit::FitRes)
    s = join([sprint(show,m,p) for p in fit.par],", ")
    print(io,"par: ",s)
    @printf io "; p-value: %.2f " fit.pval
    @printf io "; chi2: %.2f" fit.chi2
    @printf io "; chiexp: %.2f" fit.chiexp
    @printf io "; chi2/chiexp: %.2f " fit.chi2/fit.chiexp
    (isnothing(fit.extra) || !haskey(fit.extra,:fit_errors)) && return nothing
    print(io,"; errors: ", fit.extra.fit_errors)
end

# function Base.show(io::IO, m::MIME"text/plain", fit::FitRes{NT}) where NT<:NamedTuple
#     Base.show(io, fit.par...)
# end


## Numerical errors and warnings recorded in `fit.fit_errors`

@doc raw"""
    FitErrors

Bit flag recording the numerical errors and warnings occurred during a fit. It is stored in `fit.fit_errors`,
which is present only if at least one of them occurred. Members:

  - `NO_ERRORS`: no error occurred.
  - `NEG_EIGENVALUES` (error): significantly negative eigenvalues in ``K`` or ``\nu`` while computing `pval` and `chiexp`.
    Thrown as a [`NumericalError`](@ref) unless `warn_on_error = true` (see [`FitOptions`](@ref)); in that case
    they are set to zero and the computation continues.
  - `ALL_NOISE_FREE` (warning): ``\chi^2 > 0`` but all the data directions were declared noise-free
    (``\chi^2_{\rm exp} = 0``), so the returned `pval = 1.0` is not meaningful. Never thrown.

Errors are thrown unless `warn_on_error = true`, warnings never are. Every error turned into a warning and every
warning is written to `logfile`, and the first occurrence of each flag in the session is also reported on `stdout`.

Flags combine with `|`; use `flag in errs` to test a single flag and `Bool(errs)` to check whether
any error occurred. See also [`has_issues`](@ref) and [`issues`](@ref).
"""
@bitflag FitErrors::UInt8 NO_ERRORS = 0 NEG_EIGENVALUES ALL_NOISE_FREE

Base.Bool(e::FitErrors) = e != NO_ERRORS
Base.in(flag::FitErrors, e::FitErrors) = (flag & e) == flag

const _FIT_ERROR_MSG = Dict(
    NEG_EIGENVALUES => "Significantly negative eigenvalues in K or ν",
    ALL_NOISE_FREE  => "chi2 > 0 but all data directions were declared noise-free; the returned p-value = 1.0 is not meaningful",
)

"""
    NumericalError(msg)
    NumericalError(flag::FitErrors)

Numerical problem occurred during a fit, printed as `Numerical Error: msg`. Depending on the flag
(see [`FitErrors`](@ref)) it is either thrown, or only recorded in `fit.fit_errors` and returned by [`issues`](@ref).
"""
struct NumericalError <: Exception
    msg::String
end
NumericalError(flag::FitErrors) = NumericalError(_FIT_ERROR_MSG[flag])
Base.showerror(io::IO, e::NumericalError) = print(io, "Numerical Error: ", e.msg)

# Flags already reported on stdout in this session: the stdout warning is printed once per flag.
const _WARNED_ON_STDOUT = Ref(NO_ERRORS)

"""
    __numerical_warning(flag::FitErrors[, msg])

Print a one-time (per flag and session) warning on `stdout` and return `flag`, so that the caller can record it.
`msg` overrides the default message of `flag` in the printed warning.
"""
function __numerical_warning(flag::FitErrors, msg::AbstractString = _FIT_ERROR_MSG[flag])
    if !(flag in _WARNED_ON_STDOUT[])
        _WARNED_ON_STDOUT[] |= flag
        printstyled(stdout, "Warning: ", bold = true, color = :yellow)
        println(stdout, sprint(showerror, NumericalError(msg)), " (further occurrences are not shown). Check logfile")
    end
    return flag
end

"""
    __numerical_error(flag::FitErrors, warn_on_error::Bool)

Throw `NumericalError(flag)` unless `warn_on_error`. Otherwise turn it into a warning (see [`__numerical_warning`](@ref))
and return `flag`.
"""
__numerical_error(flag::FitErrors, warn_on_error::Bool) =
    warn_on_error ? __numerical_warning(flag) : throw(NumericalError(flag))

# NamedTuple with the `fit_errors` entry of `FitRes.extra`, present only if something occurred.
__fit_errors_extra(errs::FitErrors) = Bool(errs) ? (; fit_errors = errs) : (;)

"""
    has_issues(fit::FitRes)

`true` if a numerical error or warning was recorded during the fit, i.e. if `fit.fit_errors` is present.
See [`issues`](@ref) and [`FitErrors`](@ref).
"""
has_issues(f::FitRes{Nothing}) = false
has_issues(f::FitRes{<:NamedTuple}) = haskey(f.extra, :fit_errors) && Bool(f.extra.fit_errors)

"""
    issues(fit::FitRes)
    issues(errs::FitErrors)

Vector of the [`NumericalError`](@ref)s recorded during a fit (errors turned into warnings by `warn_on_error`,
and warnings). Empty if none occurred. The raw flags are stored in `fit.fit_errors` (see [`FitErrors`](@ref)).
"""
issues(f::FitRes) = has_issues(f) ? issues(f.extra.fit_errors) : NumericalError[]
issues(e::FitErrors) = [NumericalError(flag) for flag in instances(FitErrors) if Bool(flag) && flag in e]

# Write the recorded errors and warnings to the logfile
function __log_fit_errors(logfile, errs::FitErrors)
    for err in issues(errs)
        println(logfile, "\t\tWarning:    ", sprint(showerror, err))
    end
end
__log_fit_errors(logfile, f::FitRes) = has_issues(f) && __log_fit_errors(logfile, f.extra.fit_errors)

## auxiliary function for uwreal

compute_error_for_logging(logfile, p) = uwerr.(p)
compute_error_for_logging(logfile::Base.DevNull,p) = nothing


## Ranges
using Printf

abstract type AbstractUpdate end
struct ALL <:AbstractUpdate end
struct TMAX_SPAN <:AbstractUpdate end
struct TMIN_SPAN <:AbstractUpdate end
struct TMINMAX_SPAN <:AbstractUpdate end
struct TMIN_TIED <: AbstractUpdate end
struct TMAX_TIED <: AbstractUpdate end
mutable struct Ranges{T<:AbstractUpdate}
    tmin
    tmax
    is
    ie
    step
    Ranges(tmin, tmax, step=1) = Ranges(tmin,tmax,step,eltype(tmin),eltype(tmax))
    Ranges(tmin::T,tmax::U,step,::Type{T},::Type{U}) where {T<:Number,U<:Number} = new{ALL}(tmin,tmax,tmin,tmax,step)
    Ranges(tmin::T,tmax::U,step,::Type{S},::Type{V}) where {T,U,S<:Number,V<:Number} = new{TMINMAX_SPAN}(tmin,tmax,tmin[1],tmax[1],step)
    Ranges(tmin::T,tmax::U,step,::Type{T},::Type{V}) where {T<:Number,U,V<:Number}  = new{TMAX_SPAN}(tmin,tmax,tmin,tmax[1],step)
    Ranges(tmin::T,tmax::U,step,::Type{V},::Type{U}) where {T, U<:Number,V<:Number} = new{TMIN_SPAN}(tmin,tmax,tmin[1],tmax,step)
    Ranges(tmin::Function,tmax::T,step,::Type{Any},::Type{U}) where {T,U<:Number} = new{TMIN_TIED}(tmin,tmax,tmin(tmax[1]),tmax[1],step)
    Ranges(tmin::T,tmax::Function,step,::Type{U},::Type{Any}) where {T,U<:Number} = new{TMAX_TIED}(tmin,tmax,tmin[1],tmax(tmin[1]),step)
end

function Base.iterate(r::Ranges{T}) where T<:AbstractUpdate
    r.is=r.tmin[1]
    r.ie=r.tmax[1]
    _r = range(r.is,r.ie,step=r.step)
    isempty(_r) || return _r,1
    return Base.iterate(r,1)
end

function Base.iterate(r::Ranges{ALL},state)
    if r.ie-r.is <= 1
        r.ie -=1
        r.ie == r.tmin && return nothing
        r.is = r.tmin
        return range(r.is,r.ie,step = r.step), state+1
    end
    r.is +=1
    _r = range(r.is,r.ie,step=r.step)
    isempty(_r) || return _r,state+1
    return Base.iterate(r,state+1)
end

function Base.iterate(r::Ranges{TMAX_SPAN},state)
    if r.ie-r.is <=1
        i = findlast(r.ie.== r.tmax)
        i == lastindex(r.tmax) && return nothing
        r.is = r.tmin
        r.ie = r.tmax[i+1]
        return range(r.is,r.ie,step=r.step),state+1
    end
    r.is +=1
    _r = range(r.is,r.ie,step=r.step)
    isempty(_r) || return _r,state+1
    return Base.iterate(r,state+1)
end

function Base.iterate(r::Ranges{TMIN_SPAN},state)
    if r.ie-r.is <=1
        i = findlast(r.is.== r.tmin)
        i == lastindex(r.tmin) && return nothing
        r.is = r.tmin[i+1]
        r.ie = r.tmax
        return range(r.is,r.ie,step=r.step),state+1
    end
    r.ie -=1
    _r = range(r.is,r.ie,step=r.step)
    isempty(_r) || return _r,state+1
    return Base.iterate(r,state+1)
end

function Base.iterate(r::Ranges{TMINMAX_SPAN},state)
    if r.is == r.tmin[end]
        r.ie == r.tmax[end] && return nothing
        i= findlast(r.ie==t for t in r.tmax)
        r.ie=r.tmax[i+1]
        r.is=r.tmin[1]
    else
        i= findlast(r.is==t for t in r.tmin)
        r.is = r.tmin[i+1]
    end
    _r = range(r.is,r.ie,step=r.step)
    isempty(_r) || return _r,state+1
    return Base.iterate(r,state+1)
end

function Base.iterate(r::Ranges{TMAX_TIED},state = 1)
    state > length(r.tmin) && return nothing
    r.is = r.tmin[state]
    r.ie = r.tmax(r.is)
    return range(r.is,r.ie,step=r.step), state +1
end

function Base.iterate(r::Ranges{TMIN_TIED},state = 1)
    state > length(r.tmax) && return nothing
    r.ie = r.tmax[state]
    r.is = r.tmin(r.ie)
    return range(r.is,r.ie,step=r.step), state +1
end

Base.IteratorSize(::Ranges{T}) where T <:AbstractUpdate = Base.HasLength()

function Base.length(r::Ranges{ALL})
    L = r.tmax-r.tmin+1
    div(L*(L-1),2)
end

Base.length(r::Ranges{TMIN_SPAN}) = sum(r.tmax<=t ? 0 : r.tmax-t for t in r.tmin)
Base.length(r::Ranges{TMAX_SPAN}) = sum(t<=r.tmin ? 0 : t-r.tmin for t in r.tmax)
Base.length(r::Ranges{TMINMAX_SPAN}) = sum(t<=T  for T in r.tmax, t in r.tmin )
Base.length(r::Ranges{TMAX_TIED}) = length(r.tmin)
Base.length(r::Ranges{TMIN_TIED}) = length(r.tmax)

Base.print(io::IO,r::Ranges{TMIN_SPAN}) = @printf io "Tmin span in [%d,%d], tmax start in %d" r.tmin[1] r.tmin[end] r.tmax

Base.print(io::IO,r::Ranges{TMAX_SPAN}) = @printf io "Tmax span in [%d,%d], tmin starts in %d" r.tmax[1] r.tmax[end] r.tmin

Base.print(io::IO,r::Ranges{TMINMAX_SPAN}) = @printf io "Tmin span in [%d,%d], tmax span in [%d,%d]" r.tmin[1] r.tmin[end] r.tmax[1] r.tmax[end]

Base.print(io::IO,r::Ranges{ALL}) = @printf io "All fit in [%d,%d]" r.tmin r.tmax


struct K_matrix end

struct nu_matrix
    Ctol::Float64
    nu_matrix(Ctol::Float64) = new(Ctol)
    nu_matrix(;Ctol::Float64 = 0.0) = new(Ctol)
end

struct MonteCarlo{T<:AbstractRNG}
    rng::T
    nmc::Int64
    function MonteCarlo(rng::S,n::Int64) where {S<:AbstractRNG}
        (n >= 0) || throw(ArgumentError("MonteCarlo{T<:AbstractRNG}: nmc must be positive"))
        return new{S}(rng,n)
    end
    MonteCarlo(rng::S) where {S<:AbstractRNG} = MonteCarlo(rng,10_000)
    MonteCarlo(n::Int64) = MonteCarlo(Random.default_rng(),n)
    MonteCarlo() = MonteCarlo(Random.default_rng(),10_000)
end

struct IMHOF end
