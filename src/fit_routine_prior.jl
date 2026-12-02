@doc raw"""
     fit_routine_prior(model, xdata, ydata, prior, npar; kwargs...)
     fit_routine_prior(model, xdata, ydata, prior, npar, opts::FitOptions)
     fit_routine_prior(models::AbstractArray{<:Function}, xdata, ydata, prior, npar; kwargs...)

Fit `ydata` with `model`, constraining part of the parameters with Gaussian priors.

`model` is called as `model(x, p, q)`, where `p` are the `npar` free parameters and `q` the `length(prior)`
parameters constrained by the priors. The fit minimises
```math
\chi^2 = \sum_{ij} (y_i - f_i)\, W_{ij}\, (y_j - f_j) + \sum_k \frac{(q_k - \mu_k)^2}{\sigma_k^2}
```
and returns a [`FitRes`](@ref) whose `par` holds `p` followed by `q`, with the prior stored in `extra.prior`.
The keyword arguments are the fields of [`FitOptions`](@ref).

# Priors as `uwreal` vs. priors as tuples

The two forms differ in how the prior width ``\sigma_k`` is interpreted:

  - `prior::AbstractVector{uwreal}`: each prior is an observable with its own uncertainty. The priors are
    appended to the data, so ``\sigma_k`` **is propagated** to the fit parameters, and it enters `chiexp`
    and `pval` like any other data point.

  - `prior::AbstractVector{<:Tuple{<:Real,<:Real}}`: each prior is given as `(μ_k, σ_k)`. Here ``\sigma_k``
    is **not an error but a tuning parameter** that sets how strongly ``q_k`` is pulled towards ``\mu_k``.
    It enters ``\chi^2`` (and hence the central values and the curvature used for the error propagation),
    but it is **not propagated** to the fit parameters: their errors come from `ydata` only.

# `chiexp` and `pval`

In both cases `chiexp` and `pval` are computed with `pvalue_and_chiexp`, as in [`fit_routine`](@ref), using the
`pval_matrix` and `pval_method` options.

With tuple priors, `chiexp` and `pval` are computed as if the priors were data: each prior is turned into an
independent `uwreal` with mean ``\mu_k`` and error ``\sigma_k``, appended to `ydata`, and the full weight
matrix, prior terms included, is used. The covariance of the extended data is block diagonal, with the data
covariance `C` and ``\sigma_k^2`` along the prior directions. These `uwreal`s are used only for `chiexp` and
`pval`: the errors of the fit parameters still come from `ydata` only. This is the only difference with
respect to passing the same priors as `uwreal`.

!!! warning
    The priors are registered in the ADerrors workspace with the ensemble labels
    `"fit_routine_prior #1"`, `"fit_routine_prior #2"`, ... (one per prior, so that they are independent).
    Do not use these labels for your own data: observables sharing an ensemble label are treated by
    ADerrors as correlated.
"""
fit_routine_prior(model, xdata, ydata, prior, npar::Int64; kwargs...) =
    fit_routine_prior(model, xdata, ydata, prior, npar, FitOptions(; kwargs...))

function fit_routine_prior(model::Function,xdata::AbstractArray{<:Real},ydata::AbstractVector{uwreal},prior::AbstractVector{uwreal},npar::Int64,
                           opts::FitOptions)
    guess = get_guess(opts, npar)
    nobs = length(ydata)
    nprior = length(prior)
    length(xdata)==nobs || error("xdata and ydata musth be of the same size")
    F(i::AbstractVector,par) = vcat(model(xdata,par[1:npar],par[npar+1:npar+nprior]), par[npar+1:npar+nprior])
    guess = vcat(guess,value.(prior))
    y = vcat(ydata,prior)
    fit = fit_routine(F, collect(eachindex(y)), y, length(guess),
                      with(opts; guess=guess, logfile=devnull))
    __log_fit_errors(opts.logfile, fit)
    return FitRes(;fit...,prior=prior)
end

function fit_routine_prior(model::Function,
                           xdata::AbstractArray{<:Real},
                           ydata::AbstractVector{uwreal},
                           prior::AbstractVector{<:Tuple{<:Real,<:Real}},
                           npar::Int64,
                           opts::FitOptions)
    ydata = collect(ydata)   # ADerrors.fit_error needs a Vector{uwreal}
    (; corr, W, logfile, C, cov_func, pval_method) = opts
    wpm = _dict_name_to_id(opts.wpm)   # ADerrors.fit_error only accepts ensemble ids
    guess = get_guess(opts, npar)
    nobs = length(ydata)
    nprior = length(prior)
    length(xdata)==nobs || error("xdata and ydata musth be of the same size")
    F(i::AbstractVector,par) = vcat(model(xdata,par[1:npar],par[npar+1:npar+nprior]), par[npar+1:npar+nprior])
    vprior = Float64.(getfield.(prior,1))
    eprior = Float64.(getfield.(prior,2))
    guess = vcat(guess,vprior)
    y = vcat(value.(ydata),vprior)
    [uwerr(y, wpm) for y in ydata]
    if length(W) ==0
        if corr
            W = zeros(nobs+nprior,nobs+nprior)
            C = length(C) ==0 ? cov_func(ydata, wpm) : C
            W[1:nobs,1:nobs] .= inv(Symmetric(C))
            for i in nobs+1:nobs+nprior
                W[i,i] = 1/eprior[i-nobs]^2
            end
        else
            W = vcat([1/y.err^2 for y in ydata],1 ./eprior.^2)
        end
    elseif size(W,1) == nobs
        if corr
            _W = zeros(nobs+nprior,nobs+nprior)
            _W[1:nobs,1:nobs] .= W
            for i in nobs+1:nobs+nprior
                _W[i,i] = 1/eprior[i-nobs]^2
            end
            W = _W
        else
            W = vcat(W,1 ./eprior.^2)
        end
    end
    fit = LsqFit.curve_fit(F,xdata,y,W,guess)

    chisq(p,d) = get_chi(F,xdata,p,vcat(d,vprior),W)
    chi2 = sum(fit.resid.^2)
    par = fit_error(chisq,LsqFit.coef(fit),ydata,wpm,W,false)

    # p-value and chiexp, computed as in `fit_routine`. For this step only, each prior is turned into an
    # independent uwreal of mean μ_k and error σ_k (one label per prior, so ADerrors treats them as
    # uncorrelated). They are not used for `par`: only `ydata` is propagated (see the documentation).
    yprior = [uwreal([m, e], "fit_routine_prior #$i") for (i, (m, e)) in enumerate(zip(vprior, eprior))]
    yext = vcat(ydata, yprior)
    isempty(C) && (C = cov_func(ydata, wpm))
    Cext = zeros(nobs+nprior, nobs+nprior)
    Cext[1:nobs,1:nobs] .= C
    for k in 1:nprior
        Cext[nobs+k,nobs+k] = eprior[k]^2
    end
    pval_matrix = check_cov(Cext, opts.pval_matrix)
    pval, chiexp, errs = pvalue_and_chiexp(F, chi2, LsqFit.coef(fit), xdata, yext, W;
                                           wpm=wpm, pval_matrix=pval_matrix, pval_method=pval_method,
                                           cov_func=cov_func, C=Cext, warn_on_error=opts.warn_on_error)

    compute_error_for_logging(logfile,par);
    println(logfile, "fit_routine output:")
    println(logfile, "\t\tFit routine in [$(xdata[1]),...,$(xdata[end])]")
    println(logfile, "\t\tparameters :")
    for p in par
        println(logfile,"\t\t\t",p)
    end
    println(logfile, "\t\tchi2:       ", chi2)
    println(logfile, "\t\tchiexp:     ", chiexp)
    println(logfile, "\t\tpvalue:     ", pval)
    __log_fit_errors(logfile, errs)

    return FitRes(; par=par,chi2=chi2,chiexp=chiexp,pval=pval,prior=prior, __fit_errors_extra(errs)...)
end

function fit_routine_prior(models::AbstractArray{<:Function},
                           xdata::AbstractVector{<:AbstractVector},
                           ydata::AbstractVector{<:AbstractVector{ADerrors.uwreal}},
                           prior::AbstractVector,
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

    WW = length(W)==0 ? W : make_matrix(W);
    CC = length(C)==0 ? C : make_matrix(C);

    function Model(x::AbstractVector,p::AbstractVector,prior::AbstractVector;models =models, Nmodel::Int64=Nmodel,ndata::Vector{Int64}=ndata)
        res = Vector{Any}(undef,Nmodel)
        res[1] = models[1](x[1:ndata[1]],p,prior)
        is= 1
        ie= 0
        for i in 1:Nmodel
            ie += ndata[i]
            rd = is:ie
            res[i] = models[i](x[rd],p,prior)
            is = ie +1
        end
        return vcat(res...)
    end

    fit = fit_routine_prior(Model,X,Y,prior,npar, with(opts; W=WW, C=CC, logfile=devnull))
    compute_error_for_logging(logfile, fit.par)
    flag = typeof(xdata) <: AbstractArray{<:AbstractArray{ADerrors.uwreal}}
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
