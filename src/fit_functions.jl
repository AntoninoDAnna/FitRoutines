@doc """
    get_chi(model,x,par,data,W::AbstractMatrix)
    get_chi(model,x,par,data,W::AbstractVector)

It computes the chi square of a fit. `model` is called as `model(x, par)` and returns the vector of predictions.
If `W::AbstractVector` the chi square is computed for an uncorrelated fit
If `W::AbstractMatrix` the chi square is computed for a correlated fit

It assumes that `x`, `data` and `W` have compatible dimensions.
"""
function get_chi(model,x,par,data,W::AbstractMatrix)
    ytrue = model(x,par)
    return sum((data[i]-ytrue[i]) * W[i,j] * (data[j]-ytrue[j]) for i in axes(W,1), j in axes(W,2))
end

function get_chi(model,x,par,data,W::AbstractVector)
    ytrue = model(x,par)
    return sum((data[i]-ytrue[i])^2 * W[i] for i in eachindex(W))
end

__compute_W(ydata, corr, C) = corr ? Matrix(inv(Symmetric(C))) : [1/y.err^2 for y in ydata]

function check_cov(C::AbstractMatrix{Float64},k::K_matrix)
    λ = sort(eigvals(Symmetric(C)), rev=true)
    if any(<(1e-12*λ[1]),λ)
        @warn "Negative eigenvalue(s) in C. P-value through K was requested, continuing with the analysis" maxlog=1
    end
    return k
end

function check_cov(C::AbstractMatrix{Float64},k::nu_matrix,)
    λ = sort(eigvals(Symmetric(C)), rev=true)
    if any(<(k.Ctol),λ)
        tol = λ[1]*1e-12
        @warn "Eigen values smaller that $(k.Ctol) found.  P-value through ν was requested, Ctol updated to 1e-12 λmax = $tol."
        return nu_matrix(tol)
    end
    return k
end

@doc raw"""
        fit_routine(model::Function,xdata::AbstractArray{<:Real},ydata::AbstractVector{ADerrors.uwreal},npar; kwargs...)
        fit_routine(model::Function,xdata::AbstractVector{uwreal},ydata::AbstractVector{ADerrors.uwreal},npar; kwargs...)
        fit_routine(model, xdata, ydata, npar, opts::FitOptions)

It executes a fit of the `ydata` with the fit function `model`.

# Arguments:

  - `model`: Fit function used to fit the data. It is always called as `model(xdata, p)`, with `xdata` the whole
             vector of independent variables, and must return the vector of predictions.
  - `xdata`: indipendent variable in the fit. It can be an `AbstractArray{<:Real}`, that is the "default" method, or
             a `AbstractVector{uwreal}`. In the latter case, the values of `xdata` become auxiliary fit parameters `q`
             (one per point) and the method fits `vcat(ydata, xdata)` with
```math
F(p, q) = \begin{pmatrix} \mathrm{model}(q, p) \\ q \end{pmatrix},
```
             i.e. `model` is called with the vector `q` in place of `xdata`. The returned parameters are `p` followed by `q`.
  - `ydata`: Data variable that carries the error, as an `AbstractVector{uwreal}`
  - `npar`: number of parameters used in the fit.

# Keyword parameters:

The keyword arguments are the fields of [`FitOptions`](@ref): `wpm`, `corr`, `W`, `guess`, `logfile`,
`pval_matrix`, `pval_method`, `C` and `cov_func`. They can also be passed at once as a `FitOptions` object.

# Returns
It returns a `FitRes` with fields:
  - `par`:    fit parameter as `Vector{uwreal}`
  - `chi2`:   chisquare,
  - `chiexp`: chisquare expected
  - `pval`:   pvalue
  - `extra`:  A `NamedTuple` with field `corr::Bool`.  `corr` is true if the fit is correlated.
"""
fit_routine(model, xdata, ydata, npar::Int64; kwargs...) =
    fit_routine(model, xdata, ydata, npar, FitOptions(; kwargs...))

function fit_routine(model::Function,
                     xdata::AbstractArray{<:Real},
                     ydata::AbstractVector{uwreal},
                     npar::Int64,
                     opts::FitOptions)
    (; corr, W, logfile, pval_matrix, pval_method, C, cov_func, warn_on_error, do_pval) = opts
    ydata = collect(ydata)   # ADerrors.fit_error needs a Vector{uwreal}
    wpm = _dict_name_to_id(opts.wpm)   # ADerrors.fit_error only accepts ensemble ids
    guess = get_guess(opts, npar)
    nobs = length(ydata)
    length(xdata)!=nobs &&  error("xdata and ydata must be of the same size")

    [uwerr(y, wpm) for y in ydata]

    isempty(C) && (C = cov_func(ydata,wpm))

    pval_matrix = check_cov(C,pval_matrix);

    isempty(W) && (W = __compute_W(ydata,corr,C))

    fit = LsqFit.curve_fit(model,xdata,ADerrors.value.(ydata),W,guess)

    chisq(p,d) = get_chi(model,xdata,p,d,W)
    chi2 = sum(fit.resid.^2)
    par = ADerrors.fit_error(chisq,LsqFit.coef(fit),ydata,wpm,W,false,pval=false)
    pval, chie, errs = if do_pval
        pvalue_and_chiexp(model,chi2, coef(fit),xdata, ydata, W, wpm=wpm, pval_matrix=pval_matrix, pval_method=pval_method,
                          cov_func=cov_func,C=C, warn_on_error=warn_on_error)
    else

        -1.0, chiexp(model,chi2, coef(fit),xdata, ydata, W, wpm=wpm, pval_matrix=pval_matrix, cov_func=cov_func, C=C,
                     warn_on_error=warn_on_error)...
    end
    compute_error_for_logging(logfile,par);
    println(logfile, "fit_routine output:")
    println(logfile, "\t\tFit routine in [$(xdata[1]),...,$(xdata[end])]")
    println(logfile, "\t\tparameters :")
    for p in par
        println(logfile,"\t\t\t",p)
    end
    println(logfile, "\t\tchi2:       ", chi2)
    println(logfile, "\t\tchiexp:     ", chie)
    println(logfile, "\t\tpvalue:     ", pval)
    __log_fit_errors(logfile, errs)

    return FitRes(; par=par, chi2=chi2, chiexp=chie, pval=pval, corr=corr, __fit_errors_extra(errs)...)
end

"""
        check_size(M,n)

Check if `M` has sizes all equal to n or if is empty
"""
function check_sizes(M,n)
    if length(M) ==0 || all(size(M) .== n)
        return true
    end
    return false
end

function fit_routine(model::Function,
                     xdata::AbstractVector{ADerrors.uwreal},
                     ydata::AbstractVector{ADerrors.uwreal},
                     npar::Int64,
                     opts::FitOptions)
    (; wpm, corr, W, logfile, C, cov_func) = opts
    guess = get_guess(opts, npar)
    Nx = length(xdata)
    if (Nx != length(ydata))
        error("[FitRoutines] Error: xdata and ydata must have the same dimension")
    end
    Ndata = 2Nx; ## in total we have 2*lengt(xdata) data points
    data = vcat(ydata,xdata)
    if !check_sizes(W,Ndata)
        error("[FitRoutines] Error: W does not have the correct sizes")
    end
    if !check_sizes(C,Ndata)
        error("[FitRoutines] Error: C does not have the correct sizes")
    end

    [uwerr(d, wpm) for d in data]
    isempty(C) && (C = cov_func(data,wpm))
    isempty(W) && (W = __compute_W(data,corr,C))

    # model is called with the whole vector q of auxiliary parameters in place of xdata
    function fit_func(x, p)
        q = p[npar+1:npar+Nx]
        return vcat(model(q, p[1:npar]), q)
    end
    new_guess = [guess; value.(xdata)]
    fit = fit_routine(fit_func,zeros(Ndata),data,npar+Nx, with(opts; guess=new_guess, W=W, C=C, logfile=devnull))

    compute_error_for_logging(logfile,fit.par);
    println(logfile, "fit_routine output:")
    println(logfile, "\t\txdata carries uncertainty")
    println(logfile, "\t\tFit routine in [$(xdata[1].mean),...,$(xdata[end].mean)]")
    println(logfile, "\t\tFit parameters:")
    for i in 1:npar
        println(logfile,"\t\t\t",fit.par[i])
    end
    println(logfile, "\t\tauxiliary fit parameter:")
    println(logfile, "\t\t\txdata[i] \t q[i]")
    for i in 1:Nx
        println(logfile, "\t\t\t",xdata[i]," \t ", fit.par[npar+i])
    end
    println(logfile, "\t\tchi2:       ", fit.chi2)
    println(logfile, "\t\tchiexp:     ", fit.chiexp)
    println(logfile, "\t\tpvalue:     ", fit.pval)
    __log_fit_errors(logfile, fit)
    return fit
end

@doc raw"""
        fit_routine(model::AbstractArray{<:Function},
                    xdata::AbstractVector{<:AbstractVector},
                    ydata::AbstractVector{<:AbstractVector{ADerrors.uwreal}},npar; kwargs...)
        fit_routine(models, xdata, ydata, npar, opts::FitOptions)


It executes a combined fit of the `ydata` with the fit functions in `model`. The method define the general model `F(X_{mi},p) = model[m](xdata[i],p)`
and call `fit_routine(F,vcat(xdata),vcat(ydata),npar;kwargs....)`. The `kwargs` parameters are accordingly updated to reflect the new function.
The keyword arguments are the fields of [`FitOptions`](@ref). `W` and `C` can also be given as a vector with one matrix per model,
in which case they are combined in a block-diagonal matrix.

# Returns
It returns a `NamedTuple` with names:
  - `:par`:    fit parameter as `Vector{uwreal}`
  - `:chi2`:   chisquare,
  - `:chiexp`: chisquare expected
  - `:pval`:   pvalue
"""
function fit_routine(models::AbstractArray{<:Function},
                     xdata::AbstractVector{<:AbstractVector},
                     ydata::AbstractVector{<:AbstractVector{ADerrors.uwreal}},
                     npar::Int64,
                     opts::FitOptions)
    (; W, C, logfile) = opts

    Nmodel = length(models)
    ndata = length.(xdata)
    Ntotal = sum(ndata);
    if !(length(xdata) == length(ydata) == Nmodel)
        error("[FitRoutines] Error: you need the same number of model, xdata and ydata")
    end
    if !(length(W) == 0 || length(W)==Nmodel || length(W) == Ntotal^2)
        error("[FitRoutines] Error: You need to pass a W matrix for model, for all the data or none")
    end
    if !(length(C) == 0 || length(C)==Nmodel || length(C) == Ntotal^2)
        error("[FitRoutines] Error: You need to pass a C matrix for model, for all the data or none")
    end
    if !all(length.(ydata).== ndata)
        error("[FitRoutines] Error: Mismatch in xdata and ydata. Make sure that the data corresponds")
    end
    X = vcat(xdata...)
    Y = vcat(ydata...)

    function make_matrix(M::Vector{<:AbstractMatrix})
        aux = zeros(Ntotal,Ntotal)
        ie = 0
        for m in 1:Nmodel
            is = ie+1
            ie += ndata[m];
            aux[is:ie,is:ie] .= M[m]
        end
        return aux
    end
    make_matrix(M::T where {T<:AbstractMatrix}) = M

    WW = !isempty(W) ? make_matrix(W) : W ;
    CC = !isempty(C) ? make_matrix(C) : C ;

    function Model(x::AbstractVector,p::AbstractVector;models =models, Nmodel::Int64=Nmodel,ndata::Vector{Int64}=ndata)
        res = Vector{Any}(undef,Nmodel)
        res[1] = models[1](x[1:ndata[1]],p)
        is= 1
        ie= 0
        for i in 1:Nmodel
            ie += ndata[i]
            rd = is:ie
            res[i] = models[i](x[rd],p)
            is = ie +1
        end
        return vcat(res...)
    end

    fit = fit_routine(Model,X,Y,npar, with(opts; W=WW, C=CC, logfile=devnull))
    compute_error_for_logging(logfile, fit.par)
    flag = eltype(xdata) <: AbstractArray{ADerrors.uwreal}
    println(logfile, "fit_routine output:")
    if flag
        println(logfile, "\t\txdata carries uncertainty")
    end
    println(logfile, "\t\tGlobal fit with $Nmodel functions")
    for nm in 1:Nmodel
        println(logfile,"---Model $(nm)---")
        println(logfile, "\t\tFit routine in [$(xdata[nm][1]),...,$(xdata[nm][end])]")
    end
    println(logfile, "\t\tFit parameters:")
    for i in 1:npar
        println(logfile,"\t\t\t",fit.par[i])
    end
    if flag
        off = npar
        println(logfile, "\t\tauxiliary fit parameter:")
        for nm in 1:Nmodel
            println(logfile,"---Model $(nm)---")
            println(logfile, "\t\t\txdata[m][i] \t q[i]")
            for i in eachindex(xdata[nm])
                println(logfile, "\t\t\t",xdata[nm][i]," \t ", fit.par[off+i])
            end
            off += length(xdata[nm])
        end
    end
    println(logfile, "\t\tchi2:       ", fit.chi2)
    println(logfile, "\t\tchiexp:     ", fit.chiexp)
    println(logfile, "\t\tpvalue:     ", fit.pval)
    __log_fit_errors(logfile, fit)
    flush(logfile)
    return fit
end
