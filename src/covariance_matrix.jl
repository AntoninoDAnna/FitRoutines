function _cov_sym(a::Vector{uwreal}, ws::ADerrors.wspace, wpm::Dict{Int64,Vector{Float64}})

    for i in 1:length(a)
        ADerrors.uwerror(a[i], ws, wpm)
    end
    ids = ADerrors.unique_ids_multi(a, ws)
    nid = length(ids)
    iw  = zeros(Int64, nid)

    for k in 1:length(a)
        for j in 1:length(a[k].ids)
            for i in 1:nid
                if (a[k].ids[j] == ids[i])
                    iw[i] = max(iw[i], a[k].cfd[j].iw)
                end
            end
        end
    end

    cov = zeros(Float64, length(a), length(a))
    # B23 fix (diagonal): no second pass. cov[k,k] is the variance from
    # pass 1 (uwerror with the USER wpm): the observable's own window and
    # own nbin. The old max-window/4-entry-wopt second pass discarded the
    # user binning (a 4-length wopt forces nbin=1 in uwerror) and
    # clobbered a[k].cfd state (err(d) changed after cov_sym(d, wpm)).
    for k in 1:length(a)
        cov[k,k] = a[k].err^2
    end

    for j in 1:nid
        idx  = ws.map_ids[ids[j]]
        nd   = ws.fluc[idx].nd
        # B23 fix (cross-blocks): honor the USER per-id bin size, exactly as
        # uwerror does in pass 1. All observables sharing this id share the
        # same nbin, so the pass-1 windows (iw[i], already in binned units)
        # and these binned cross-covariances are mutually consistent.
        wpj  = get(wpm, ids[j], [-1.0,-1.0,-1.0,-1.0,1.0])
        nbin = (length(wpj) == 4) ? 1 : round(Int64, wpj[5])
        nbin = max(nbin, 1)
        if (nd != 1)
            # ibn is legacy and always 1 (B25 will remove it); user nbin supersedes it.
            nd_eff = div(nd, nbin)
            (nt,ip) = findmax(ws.fluc[idx].ivrep)
            nt = div(nt, 2*nbin)
            nrep = length(ws.fluc[idx].ivrep)

            ftemp1 = Dict{Int64,Vector{Complex{Float64}}}()
            ftemp2 = Dict{Int64,Vector{Complex{Float64}}}()
            ftemp3 = Dict{Int64,Vector{Complex{Float64}}}()
            for i in 1:nrep
                ns = length(ws.fluc[idx].fourier[i])
                ftemp1[i] = zeros(Complex{Float64}, ns)
                ftemp2[i] = zeros(Complex{Float64}, ns)
                ftemp3[i] = zeros(Complex{Float64}, ns)
            end

            gamm12 = zeros(Float64, nt)
            gamm21 = zeros(Float64, nt)

            # Perf (B25): the per-lag normalization nrcnt depends ONLY on
            # (ivrep, nbin), identical for every (k1,k2) pair: precompute it
            # once per ensemble instead of allocating a mapped array per lag
            # per pair.
            nrcnt_ig = zeros(Float64, nt)
            for ig in 1:nt
                nrc = 0
                for k in 1:nrep
                    if (div(ws.fluc[idx].ivrep[k], 2*nbin) > ig-1)
                        nrc += 1
                    end
                end
                nrcnt_ig[ig] = nrc
            end
        end
        for k1 in 1:length(a)-1
            v1 = 0.0
            for i in 1:length(a[k1].prop)
                if (a[k1].prop[i] && (ws.map_nob[i] == ids[j]))
                    if (nd == 1)
                        v1 = v1 + a[k1].der[i]*ws.fluc[i].delta[1]
                    else
                        c = a[k1].der[i]
                        for k in 1:nrep
                            ftemp1[k] .= ftemp1[k] .+ c .* ws.fluc[i].fourier[k]
                        end
                    end
                end
            end
            # PERF (B25): with nbin > 1, the binned ft1 depends only on k1,
            # not on k2: compute it once per k1 instead of once per (k1,k2).
            if (nd != 1) && (nbin > 1)
                ft1b = Vector{Vector{Complex{Float64}}}(undef, nrep)
                for k in 1:nrep
                    ft1b[k] = ADerrors._binned_fourier(ftemp1[k], nbin, nd,
                                                       ws.fluc[idx].ivrep[k])
                end
            end
            for k2 in k1+1:length(a)
                v2 = 0.0
                for i in 1:length(a[k2].prop)
                    if (a[k2].prop[i] && (ws.map_nob[i] == ids[j]))
                        if (nd == 1)
                            v2 = v2 + a[k2].der[i]*ws.fluc[i].delta[1]
                        else
                            c = a[k2].der[i]
                            for k in 1:nrep
                                ftemp2[k] .= ftemp2[k] .+ c .* ws.fluc[i].fourier[k]
                            end
                        end
                    end
                end

                if (nd == 1)
                    cov[k1,k2] = cov[k1,k2] + v1*v2
                else
                    # B23: bin both series with the user nbin before forming
                    # the cross products; the raw ftemp1/ftemp2 series are
                    # left untouched (their lengths are assumed by the
                    # zeroing loops below). PERF (B25):
                    #  - nbin == 1 (the standard case): _binned_fourier is
                    #    the identity on the used lags -- skip it entirely
                    #    and work in place on ftemp3, as the pre-B23 code.
                    #  - nbin > 1: ftemp1 is binned ONCE per k1 (it does not
                    #    change with k2); ft2b per pair; ft3 is a single
                    #    preallocated buffer reused for both directions.
                    if nbin == 1
                        for k in 1:nrep
                            ftemp3[k] .= ftemp1[k].*conj(ftemp2[k])
                            FFTW.ifft!(ftemp3[k])

                            for ig in 1:min(nt,length(ftemp3[k]))
                                gamm12[ig] = gamm12[ig] + real(ftemp3[k][ig])
                            end
                            ftemp3[k] .= ftemp2[k].*conj(ftemp1[k])
                            FFTW.ifft!(ftemp3[k])

                            for ig in 1:min(nt, length(ftemp3[k]))
                                gamm21[ig] = gamm21[ig] + real(ftemp3[k][ig])
                            end
                        end
                    else
                        for k in 1:nrep
                            ft2b = ADerrors._binned_fourier(ftemp2[k], nbin, nd,
                                                   ws.fluc[idx].ivrep[k])
                            ft3 = ft1b[k] .* conj(ft2b)
                            FFTW.ifft!(ft3)

                            for ig in 1:min(nt,length(ft3))
                                gamm12[ig] = gamm12[ig] + real(ft3[ig])
                            end
                            ft3 = ft2b .* conj(ft1b[k])
                            FFTW.ifft!(ft3)

                            for ig in 1:min(nt, length(ft3))
                                gamm21[ig] = gamm21[ig] + real(ft3[ig])
                            end
                        end
                    end

                    for ig in 1:nt
                        # nrcnt_ig[ig] == nrcnt (precomputed above)
                        gamm12[ig] = gamm12[ig] / (nd_eff - nrcnt_ig[ig]*(ig-1))
                        gamm21[ig] = gamm21[ig] / (nd_eff - nrcnt_ig[ig]*(ig-1))
                    end

                    dbias = gamm12[1] + sum(@view gamm12[2:iw[j]]) + sum(@view gamm21[2:iw[j]])
                    gamm12 .+= dbias/nd_eff
                    gamm21 .+= dbias/nd_eff
                    cov[k1,k2] = cov[k1, k2] + ( gamm12[1] + sum(@view gamm12[2:iw[j]]) + sum(@view gamm21[2:iw[j]]) )/nd_eff

                    for i in 1:nrep
                        fill!(ftemp2[i], zero(Complex{Float64}))
                        fill!(ftemp3[i], zero(Complex{Float64}))
                    end
                    fill!(gamm12, 0.0)
                    fill!(gamm21, 0.0)
                end
            end

            if (nd > 1)
                for i in 1:nrep
                    fill!(ftemp1[i], zero(Complex{Float64}))
                end
            end
        end
    end

    for k1 in 1:length(a)-1
        for k2 in k1+1:length(a)
            cov[k2,k1] = cov[k1,k2]
        end
    end

    return cov
end

cov_sym(v::Vector{uwreal}, wpm::Dict{Int64,Vector{Float64}}) = _cov_sym(v,ADerrors.wsg, wpm)
cov_sym(v::Vector{uwreal}) = _cov_sym(v,ADerrors.wsg,Dict{Int64,Vector{Float64}}())
cov_sym(v::Vector{uwreal}, wpm::Dict{String,Vector{Float64}}) =
    cov_sym(v, ADerrors.dict_name_to_id(wpm))
cov_sym(v::Vector{uwreal}, wpm::Dict{String,Dict{String, Real}}) =
    cov_sym(v, ADerrors.dict_name_to_id(wpm))

to_corr(cov::AbstractMatrix) = [cov[i,j]/sqrt(cov[i,i]*cov[j,j]) for i in axes(cov,1), j in axes(cov,2)]
to_cov(corr::AbstractMatrix,σ::AbstractVector) = [corr[i,j]*σ[i]*σ[j] for i in axes(corr,1), j in axes(corr,2)]
@doc raw"""
      cov_pe(vobs::AbstractVector{ADerrors.uwreal}[,wpm]; ws::ADerrors.wspace = ADerrors.wsg)

  Computes the covariance matrix of `vobs` à la `PyErrors`.

  It computes the covariance matrix as
  ```math
  C = \mathrm{diag}(\sigma_i) R(0) \mathrm{diag}(\sigma_i)
  ```
  where `\sigma_i = vobs[i].err`, and
  ```math
  R(t) = \frac{\Gamma_{ij}^{\rm MC}(t)}{\sqrt{\Gamma_{ii}^{\rm MC}(t)\Gamma_{jj}^{\rm MC}(t)}}
  ```

  This method is exact if

  ```math
  tau_int^ij = sqrt(tau_int^i tau_int^j)
  ```

  `ADerrors.uwerr` is run on `vobs` to ensure that the `\Gamma` has been computed using option in `wpm`.
  This method is stable: `C[i,j]` depends only on `vobs[i]` and `vobs[j]`
  """
function cov_pe(vobs::Vector{ADerrors.uwreal}, wpm = Dict{Int64,Vector{Float64}}(); ws::ADerrors.wspace = ADerrors.wsg)
    ids = ADerrors.unique_ids_multi(vobs, ws)
    naive_wpm = Dict(id=>[1.0,-1.0,-1.0,-1.0] for id in ids)
    corr = to_corr(cov_sym(vobs, naive_wpm))
    [uwerr(v,wpm) for v in vobs]
    return to_cov(corr,ADerrors.err.(vobs))
end


@doc raw"""
      cov_min(vobs::Vector{ADerrors.uwrela} [ws::ADerrors.wspace];ws::ADerrors.wspace = ADerrors.wsg)

  It computes the covariance matrix of `vobs` using the smallest integration window across `vobs`
  `ADerrors.uwerr` is run on `vobs` to ensure that the `\Gamma` has been computed using option in `wpm` before determining the integration window
  """
function cov_min(vobs::Vector{ADerrors.uwreal},wpm = Dict{Int64,Vector{Float64}}();ws::ADerrors.wspace = ADerrors.wsg)
    [uwerr(v,wpm) for v in vobs]
    ids = ADerrors.unique_ids_multi(vobs, ws)
    W = Dict(id=>minimum(ADerrors.window(v,id) for v in vobs if id in v.ids) for id in ids)
    wpm2 = Dict(id=>[_W,-1.0,-1.0,-1.0] for (id,_W) in W)
    return cov_sym(vobs,wpm2)
end

@doc raw"""
      cov_max(vobs::Vector{ADerrors.uwrela} [ws::ADerrors.wspace];ws::ADerrors.wspace = ADerrors.wsg)

  It computes the covariance matrix of `vobs` using the largest integration window across `vobs`
  `ADerrors.uwerr` is run on `vobs` to ensure that the `\Gamma` has been computed using option in `wpm` before determining the integration window
  """
function cov_max(vobs::Vector{ADerrors.uwreal},wpm = Dict{Int64,Vector{Float64}}();ws::ADerrors.wspace = ADerrors.wsg)
    [uwerr(v,wpm) for v in vobs]
    ids = ADerrors.unique_ids_multi(vobs, ws)
    W = Dict(id=>maximum(ADerrors.window(v,id) for v in vobs if id in v.ids) for id in ids)
    wpm2 = Dict(id=>[_W,-1.0,-1.0,-1.0] for (id,_W) in W)
    return cov_sym(vobs,wpm2)
end


function _cov(a::uwreal,b::uwreal, wpm, ws::ADerrors.wspace)
    a === b && return a.err^2
    ids = ADerrors.unique_ids_multi([a,b], ws)
    iw = zeros(Int64,length(ids))
    for (i,id) in enumerate(ids)
        for j in 1:length(a.ids)
            a.ids[j] == id || continue
            iw[i] = max(iw[i],a.cfd[j].iw)
        end
        for j in 1:length(b.ids)
            b.ids[j] == id || continue
            iw[i] = max(iw[i],b.cfd[j].iw)
        end
    end
    cov = 0.0
    for (j,id) in enumerate(ids)
        idx  = ws.map_ids[ids[j]]
        nd   = ws.fluc[idx].nd
        wpj  = get(wpm, ids[j], [-1.0,-1.0,-1.0,-1.0,1.0])
        nbin = (length(wpj) == 4) ? 1 : round(Int64, wpj[5])
        nbin = max(nbin, 1)
        if (nd != 1)
            nd_eff = div(nd, nbin)
            (nt,ip) = findmax(ws.fluc[idx].ivrep)
            nt = div(nt, 2*nbin)
            nrep = length(ws.fluc[idx].ivrep)
            ftemp1 = Dict{Int64,Vector{Complex{Float64}}}()
            ftemp2 = Dict{Int64,Vector{Complex{Float64}}}()
            ftemp3 = Dict{Int64,Vector{Complex{Float64}}}()
            for i in 1:nrep
                ns = length(ws.fluc[idx].fourier[i])
                ftemp1[i] = zeros(Complex{Float64}, ns)
                ftemp2[i] = zeros(Complex{Float64}, ns)
                ftemp3[i] = zeros(Complex{Float64}, ns)
            end
            gamm12 = zeros(Float64, nt)
            gamm21 = zeros(Float64, nt)
            nrcnt_ig = zeros(Float64, nt)
            for ig in 1:nt
                nrc = 0
                for k in 1:nrep
                    if (div(ws.fluc[idx].ivrep[k], 2*nbin) > ig-1)
                        nrc += 1
                    end
                end
                nrcnt_ig[ig] = nrc
            end
        end
        va = 0.0
        for i in 1:length(a.prop)
            if (a.prop[i] && (ws.map_nob[i] == ids[j]))
                if (nd == 1)
                    va = va + a.der[i]*ws.fluc[i].delta[1]
                else
                    c = a.der[i]
                    for k in 1:nrep
                        ftemp1[k] .= ftemp1[k] .+ c .* ws.fluc[i].fourier[k]
                    end
                end
            end
        end
        if (nd != 1) && (nbin > 1)
            ft1b = Vector{Vector{Complex{Float64}}}(undef, nrep)
            for k in 1:nrep
                ft1b[k] = ADerrors._binned_fourier(ftemp1[k], nbin, nd, ws.fluc[idx].ivrep[k])
            end
        end
        vb = 0.0
        for i in 1:length(b.prop)
            if (b.prop[i] && (ws.map_nob[i] == ids[j]))
                if (nd == 1)
                    vb = vb + b.der[i]*ws.fluc[i].delta[1]
                else
                    c = b.der[i]
                    for k in 1:nrep
                        ftemp2[k] .= ftemp2[k] .+ c .* ws.fluc[i].fourier[k]
                    end
                end
            end
        end
        if (nd == 1)
            cov +=  va*vb
        else
            if nbin == 1
                for k in 1:nrep
                    ftemp3[k] .= ftemp1[k].*conj(ftemp2[k])
                    FFTW.ifft!(ftemp3[k])
                    for ig in 1:min(nt,length(ftemp3[k]))
                        gamm12[ig] = gamm12[ig] + real(ftemp3[k][ig])
                    end
                    ftemp3[k] .= ftemp2[k].*conj(ftemp1[k])
                    FFTW.ifft!(ftemp3[k])
                    for ig in 1:min(nt, length(ftemp3[k]))
                        gamm21[ig] = gamm21[ig] + real(ftemp3[k][ig])
                    end
                end
            else
                for k in 1:nrep
                    ft2b = ADerrors._binned_fourier(ftemp2[k], nbin, nd, ws.fluc[idx].ivrep[k])
                    ft3 = ft1b[k] .* conj(ft2b)
                    FFTW.ifft!(ft3)
                    for ig in 1:min(nt,length(ft3))
                        gamm12[ig] = gamm12[ig] + real(ft3[ig])
                    end
                    ft3 = ft2b .* conj(ft1b[k])
                    FFTW.ifft!(ft3)
                    for ig in 1:min(nt, length(ft3))
                        gamm21[ig] = gamm21[ig] + real(ft3[ig])
                    end
                end
            end
            for ig in 1:nt
                gamm12[ig] = gamm12[ig] / (nd_eff - nrcnt_ig[ig]*(ig-1))
                gamm21[ig] = gamm21[ig] / (nd_eff - nrcnt_ig[ig]*(ig-1))
            end
            dbias = gamm12[1] + sum(@view gamm12[2:iw[j]]) + sum(@view gamm21[2:iw[j]])
            gamm12 .+= dbias/nd_eff
            gamm21 .+= dbias/nd_eff
            cov += (gamm12[1] + sum(@view gamm12[2:iw[j]]) + sum(@view gamm21[2:iw[j]]))/nd_eff
            for i in 1:nrep
                fill!(ftemp2[i], zero(Complex{Float64}))
                fill!(ftemp3[i], zero(Complex{Float64}))
            end
            fill!(gamm12, 0.0)
            fill!(gamm21, 0.0)
        end
        if (nd > 1)
            for i in 1:nrep
                fill!(ftemp1[i], zero(Complex{Float64}))
            end
        end
    end
    return cov
end

@doc """
    cov(vobs::AbstractVector{uwreal}, wpm =Dict{Int64,Vector{Float64}}; ws::ADerrors.wspace = ADerrors.wsg)

Computes the covariance matrix of the data `vobs`. The integration window of the diagonal element is set by calling `uwerr` on `vobs` using `wpm`. The integration window of the off-diagonal element `cov[i,j]` is set to the largest integration window between `vobs[i]` and `vobs[j]`.

This method is stable: `C[i,j]` depends only on `vobs[i]` and `vobs[j]`
"""
function cov(vobs::AbstractVector{uwreal}, wpm = Dict{Int64,Vector{Float64}}(); ws::ADerrors.wspace = ADerrors.wsg)
    [uwerr(v,wpm) for v in vobs]
    wpm = _dict_name_to_id(wpm)   # _cov looks windows up by ensemble id
    cov = zeros(length(vobs),length(vobs))
    for i in 1:lastindex(vobs)
        cov[i,i] = vobs[i].err^2
        for j in 1:i-1
            cov[i,j] = cov[j,i] = _cov(vobs[i],vobs[j], wpm, ws)
        end
    end
    return cov
end
