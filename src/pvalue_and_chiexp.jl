using Random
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

_finish_pval(method::IMHOF,eig::Vector{Float64},chi2::Float64) = ADerrors._pvalue_imhof(eig, chi2)
_finish_pval(method::MonteCarlo,eig::Vector{Float64},chi2::Float64) = ADerrors._pvalue_mc(eig, chi2, method.nmc, method.rng)

function __pval_and_chiexp(method, M::Symmetric{Float64,Matrix{Float64}}, chi2::Float64)
    eig = LinearAlgebra.eigvals(nu)
    tol = 1e-12 * maximum(eig)
    for i in eachindex(eig)
        eig[i]< -tol && error("pvalue: projected covariance has significantly negative eigenvalue(s)")
        eig[i]<= tol && (eig[i]=0)
    end
    # mean of the generalized chi^2 = tr(C*Px) = tr(nu) = sum(eig)
    chie = sum(eig)
    if chi2 > 0.0 && chie == 0.0
        @warn "pvalue: chi2 = $chi2 > 0 but all data directions were declared noise-free; the returned p-value = 1.0 is not meaningful"
    end
    (chi2 > 0.0 && chie > 0.0) || return (1.0, chie)

    return _finish_pval(method,eig,chi2)
end

_get_L(W::AbstractMatrix{Float64}) = LinearAlgebra.cholesky(W).L
_get_L(W::AbstractVector{Float64}) = sqrt.(W)
function _get_jacobian(model,x,p)
    nd = length(x)
    np = length(p)
    F(x) = model(@view(x[1:nd]),@view(x[nd+1:nd+np]))
    J = ForwardDiff.jacobian(F,vcat(x,p))
    return @view(J[:,nd+1:nd+np])
end

function _get_qperp(W::AbstractMatrix,J::AbstractMatrix)
    nd,np = size(J)
    Qr = qr(W*J)
    return collect(Qr.Q)[:,np+1:end]
end

_get_qperp(W::AbstractVector,J::AbstractMatrix) = get_qperp(Diagonal(W),J)

function _get_K(Q,W::AbstractMatrix,ydata::AbstractVector{uwreal}; wpm, cov_func)
    aux = Q' * W
    u = aux * ydata
    [uwerr(_u,wpm) for _u in u]
    return cov_func(um,wpm)
end

"""
W = diag(1/σ_i)
"""
function _get_K(Q,W::AbstractVector,ydata::AbstractVector{uwreal}; wpm,cov_func)
    u = Vector{uwreal}(undef, size(Q,2))
    @inbounds for i in eachindex(u)
        u[i] = sum(Q[j,i]*W[j]*ydata[j] for j in eachindex(ydata))
    end
    [uwerr(_u,wpm) for _u in u]
    return cov_func(u,wpm)
end

function _get_matrix(T::K_matrix, model::Function, chi2::Float64, par::AbstractVector{Float64}, xdata::AbstractVector{Float64},
                     ydata::AbstractVector{uwreal}, W::AbstractArray{Float64}; wpm::Dict{Int64,Vector{Float64}}, cov_func::Function,
                     C::AbstractMatrix{Float64})
    _W = _get_L(W)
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

function _get_matrix(T::nu_matrix, model::Function,chi2::Float64, par::AbstractVector{Float64}, xdata::AbstractVector{Float64},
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

_dict_name_to_id(D::Dict{String,T}) where T = ADerrors.dict_name_to_id(wpm)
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
                           C::AbstractMatrix{Float64} = zeros(0,0))
    (length(ydata) > length(par)) || throw(ArgumentError("pvalue: need more data points than fit parameters (m > n)"))
    M = _get_matrix(pval_matrix, model, chi2, par, xdata, ydata, W, wpm=_dict_name_to_id(wpm), cov_func=cov_func, C=C)
    return _get_pval_and_chiexp(pval_method, M, chi2)
end
