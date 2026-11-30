@doc raw"""
    fit_scan(model,xdata,ydata,npar;
             tmin=1, tmax=lastindex(xdata), kwargs...)
    fit_scan(model,xdata,ydata,npar,opts::FitOptions;
             tmin=1, tmax=lastindex(xdata))

It exectutes all the fit compatible with `tmin`, `tmax`. Return a  `Vector{FitRes}`.
All the other keyword arguments are the fields of [`FitOptions`](@ref) and are passed to every call of [`fit_routine`](@ref).
"""
fit_scan(model, xdata, ydata, npar; tmin = 1, tmax = lastindex(xdata), kwargs...) =
    fit_scan(model, xdata, ydata, npar, FitOptions(; kwargs...); tmin = tmin, tmax = tmax)

function fit_scan(model,xdata,ydata,npar,opts::FitOptions;
                  tmin = 1, tmax = lastindex(xdata))
    logfile = opts.logfile

    println(logfile,"Starting Fit Scan")
    let (xmin, xmax) = __get_scanned_region(xdata, tmin, tmax)
        Printf.@printf logfile "Scanning region [%.12e, %.12e]\n" xmin xmax
    end
    ranges = Ranges(tmin,tmax)
    println(logfile, ranges)
    flush(logfile)
    fits =Vector{Union{FitRes,Missing}}(missing, length(ranges))
    for (idx,r) in enumerate(ranges)
        length(r)<=npar && continue;
        println(logfile, "="^80, "\n")
        Printf.@printf logfile "Fit range  [%.5e, %.5e]\n" xdata[r[1]] xdata[r[end]]
        fit = try
            fit_routine(model,xdata[r],ydata[r],npar,opts)
        catch e
            e isa Base.InterruptException && rethrow(e)
            Printf.@printf logfile "Error during fit routine: %s\n" sprint(showerror, e)
            @error "Error in fit range [$(xdata[r[1]]), $(xdata[r[end]])]: $(sprint(showerror, e))"
            continue;
        end
        fits[idx] = FitRes(;fit...,x_range = [xdata[r[1]],xdata[r[end]]], idx_range = r[[1,end]])
    end
    flush(logfile)
    return collect(skipmissing(fits))
end
