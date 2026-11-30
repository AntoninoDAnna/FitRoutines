module FitRoutines

using ADerrors, LsqFit, LinearAlgebra, ForwardDiff, Random, FFTW


include("types.jl")
include("covariance_matrix.jl")
include("pvalue_and_chiexp.jl")
include("fit_options.jl")
include("fit_functions.jl")
include("fit_routine_prior.jl")
include("find_fit.jl")
include("fit_scan.jl")

export fit_routine, fit_routine_prior, FitRes, fit_scan, FitOptions
export findfirst_fit_from_scan, findall_fit_from_scan
end # module FitRoutines
