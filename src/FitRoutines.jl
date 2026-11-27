module FitRoutines

using ADerrors, LsqFit, LinearAlgebra, ForwardDiff, Random, FFTW


include("types.jl")
include("covariance_matrix.jl")
include("pvalue_and_chiexp.jl")
include("fit_functions.jl")
include("fit_routine_prior.jl")
include("find_fit.jl")
include("fit_scan.jl")
include("utils.jl")
# include("Gamma_method.jl")

export fit_routine, FitRes, fit_scan
end # module FitRoutines
