using Random
# K_matrix, nu_matrix, MonteCarlo and IMHOF are defined in types.jl

_finish_pval(method::IMHOF,eig::Vector{Float64},chi2::Float64) = ADerrors._pvalue_imhof(eig, chi2)
_finish_pval(method::MonteCarlo,eig::Vector{Float64},chi2::Float64) = ADerrors._pvalue_mc(eig, chi2, method.nmc, method.rng)

# Returns (pval, chiexp, errs), with `errs::FitErrors` the numerical warnings (`ALL_NOISE_FREE`) and the
# errors turned into warnings (`NEG_EIGENVALUES`, only with `warn_on_error = true`; otherwise thrown as `NumericalError`).
function __pval_and_chiexp(method, M::AbstractMatrix{Float64}, chi2::Float64; warn_on_error::Bool = false)
    errs = NO_ERRORS
    eig = LinearAlgebra.eigvals(Symmetric(M))
    tol = 1e-12 * maximum(eig)
    # checked once per fit; with `warn_on_error` the negative eigenvalues are set to zero below
    any(<(-tol), eig) && (errs |= __numerical_error(NEG_EIGENVALUES, warn_on_error))
    for i in eachindex(eig)
        eig[i]<= tol && (eig[i]=0)
    end
    # mean of the generalized chi^2 = tr(C*Px) = tr(nu) = sum(eig)
    chie = sum(eig)
    if chi2 > 0.0 && chie == 0.0
        # warning, never thrown: recorded in `errs` regardless of `warn_on_error`
        errs |= __numerical_warning(ALL_NOISE_FREE, "chi2 = $chi2 > 0 but all data directions were declared noise-free; the returned p-value = 1.0 is not meaningful")
    end
    (chi2 > 0.0 && chie > 0.0) || return (1.0, chie, errs)

    return _finish_pval(method,eig,chi2), chie, errs
end

# Whitening factor U of W = U'U, so that chi2 = |U (y - f)|^2.
_get_U(W::AbstractMatrix{Float64}) = LinearAlgebra.cholesky(Symmetric(W)).U
_get_U(W::AbstractVector{Float64}) = sqrt.(W)

# Jacobian of the model with respect to the parameters only
_get_jacobian(model,x,p) = ForwardDiff.jacobian(_p -> model(x,_p), collect(p))

function _get_qperp(W::AbstractMatrix,J::AbstractMatrix)
    nd,np = size(J)
    Qr = qr(W*J)
    return (Qr.Q * Matrix{Float64}(I, nd, nd))[:,np+1:end]
end

_get_qperp(W::AbstractVector,J::AbstractMatrix) = _get_qperp(Diagonal(W),J)

function _get_auxiliaries(Q,W::AbstractMatrix,ydata::AbstractVector{uwreal})
    aux = Q' * W
    u = Vector{uwreal}(undef, size(aux,1))
    for i in eachindex(u)
        u[i] = sum(aux[i,j]*ydata[j] for j in eachindex(ydata))
    end
    return u
end

function _get_auxiliaries(Q,W::AbstractVector,ydata::AbstractVector{uwreal})
    u = Vector{uwreal}(undef, size(Q,2))
    @inbounds for i in eachindex(u)
        u[i] = sum(Q[j,i]*W[j]*ydata[j] for j in eachindex(ydata))
    end
    return u
end

function _get_K(Q,W,ydata::AbstractVector{uwreal}; wpm, cov_func)
    aux = _get_auxiliaries(Q,W,ydata)
    [uwerr(_u,wpm) for _u in aux]
    return cov_func(aux,wpm)
end


function _get_matrix(T::K_matrix, model::Function, chi2::Float64, par::AbstractVector{Float64}, xdata::AbstractVector{<:Real},
                     ydata::AbstractVector{uwreal}, W::AbstractArray{Float64}; wpm::Dict{Int64,Vector{Float64}}, cov_func::Function,
                     C::AbstractMatrix{Float64})
    _W = _get_U(W)
    J = _get_jacobian(model,xdata,par)
    Qperp = _get_qperp(_W,J)
    return _get_K(Qperp,_W,ydata,wpm=wpm,cov_func=cov_func)
end

function _pvalue_get_nu(chi2::Float64, Px::Matrix{Float64},
                        data::Vector{uwreal},
                        wpm::Dict{Int64,Vector{Float64}},
                        C::AbstractMatrix{Float64},
                        n::Int64, Ctol::Float64)
    m = length(data)
    L, Pp = ADerrors._pvalue_chol_C(C, Ctol, n)
    Px_p = Pp' * Px * Pp
    nu = let
        aux2 = similar(C)
        _nu  = similar(C)
        LinearAlgebra.mul!(aux2, L', Px_p)
        LinearAlgebra.mul!(_nu, aux2, L)
        Symmetric(_nu)
    end

    return nu
end

function _get_matrix(T::nu_matrix, model::Function,chi2::Float64, par::AbstractVector{Float64}, xdata::AbstractVector{<:Real},
                     ydata::AbstractVector{uwreal}, W::AbstractArray{Float64}; wpm::Dict{Int64,Vector{Float64}}, cov_func::Function,
                     C::AbstractMatrix{Float64})
    n = length(par)   # Number of fit parameters
    m = length(ydata) # Number of data
    xav = zeros(Float64, n+m)
    for i in 1:n
        xav[i] = par[i]
    end
    for i in n+1:n+m
        xav[i] = ydata[i-n].mean
    end
    ccsq(x::Vector) = get_chi(model,xdata,view(x, 1:n), view(x, n+1:n+m),W)
    cfg = (n+m < 4) ? ForwardDiff.HessianConfig(ccsq, xav, ForwardDiff.Chunk{1}()) :
                      ForwardDiff.HessianConfig(ccsq, xav, ForwardDiff.Chunk{4}())

    hess = Array{Float64}(undef, n+m, n+m)
    ForwardDiff.hessian!(hess, ccsq, xav, cfg)
    Px = ADerrors._pvalue_px(hess, W, n, m)

    isempty(C) || size(C,1) == m || throw(ArgumentError("pvalue: C has wrong dimension"))
    isempty(C) && (C = cov_func(ydata, wpm))
    return _pvalue_get_nu(chi2, Px, ydata, wpm, C, n, T.Ctol)
end

_dict_name_to_id(D::Dict{String,T}) where T = ADerrors.dict_name_to_id(D)
_dict_name_to_id(D::Dict{Int64,T}) where T = D

function pvalue_and_chiexp(model::Function,
                           chi2::Float64,
                           par::AbstractVector{<:Real},
                           xdata::AbstractVector{<:Real},
                           ydata::AbstractVector{uwreal},
                           W::AbstractArray{<:Real};
                           wpm::Union{Dict{Int64,Vector{Float64}},Dict{String,Vector{Float64}},Nothing} = Dict{Int64,Vector{Float64}}(),
                           pval_matrix = K_matrix(),
                           pval_method = IMHOF(),
                           cov_func::Function,
                           C::AbstractMatrix{Float64} = zeros(0,0),
                           warn_on_error::Bool = false)
    (length(ydata) > length(par)) || throw(ArgumentError("pvalue_and_chiexp: need more data points than fit parameters (m > n)"))
    M = _get_matrix(pval_matrix, model, chi2, par, xdata, ydata, W, wpm=_dict_name_to_id(wpm), cov_func=cov_func, C=C)
    return __pval_and_chiexp(pval_method, M, chi2; warn_on_error = warn_on_error)
end

function __chiexp(method::K_matrix,
                  model::Function,
                  par::AbstractVector{<:Real},
                  xdata::AbstractVector{<:Real},
                  ydata::AbstractVector{uwreal},
                  W::AbstractArray{<:Real},
                  C::AbstractMatrix{<:Real},
                  wpm::wpmT)
    _W = _get_U(W)
    J = _get_jacobian(model,xdata,par)
    Qperp = _get_qperp(_W,J)
    aux = _get_auxiliaries(Qperp,_W,ydata)
    return ADerrors.trcov(Matrix{Float64}(LinearAlgebra.I,length(aux),length(aux)), aux,wpm), NO_ERRORS
end


function __chiexp(method::nu_matrix,
                  model::Function,
                  par::AbstractVector{<:Real},
                  xdata::AbstractVector{<:Real},
                  ydata::AbstractVector{uwreal},
                  W::AbstractArray{<:Real},
                  C::AbstractMatrix{<:Real},
                  wpm::wpmT)
    chisq(p,d) = get_chi(model,xdata,p,d,W)
    return ADerrors.chiexp(chisq,par,ydata,wpm,W=W,C=C), NO_ERRORS
end


function chiexp(model::Function,
                chi2::Float64,
                par::AbstractVector{<:Real},
                xdata::AbstractVector{<:Real},
                ydata::AbstractVector{uwreal},
                W::AbstractArray{<:Real};
                wpm::Union{Dict{Int64,Vector{Float64}},Dict{String,Vector{Float64}},Nothing} = Dict{Int64,Vector{Float64}}(),
                pval_matrix = K_matrix(),
                cov_func::Function,
                C::AbstractMatrix{Float64} = zeros(0,0),
                warn_on_error::Bool = false)
    (length(ydata) > length(par)) || throw(ArgumentError("chiexp: need more data points than fit parameters (m > n)"))
    return __chiexp(pval_matrix, model, par, xdata, ydata, W, C, wpm)
end
