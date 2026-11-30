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
    corr = to_corr(ADerrors.cov(vobs, naive_wpm))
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
    return ADerrors.cov(vobs,wpm2)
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
    return ADerrors.cov(vobs,wpm2)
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
