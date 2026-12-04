"""
Generalized gradient approximation (PBE) exchange-correlation.

Implements the Perdew-Burke-Ernzerhof functional (PRL 77, 3865 (1996);
78, 1396(E) (1997)) for spin-unpolarized systems, following the
formulas used by libxc (gga_x_pbe.c, gga_c_pbe.c):

Exchange (per volume):

    e_x(n, |grad n|) = n * eps_x^LDA(n) * F_x(s)
    s = |grad n| / (2 k_F n),  k_F = (3 pi^2 n)^(1/3)
    F_x(s) = 1 + kappa - kappa / (1 + mu s^2 / kappa)

with kappa = 0.804 and mu = beta_x pi^2/3, beta_x = 0.06672455060314922.

Correlation (per volume):

    e_c(n, |grad n|) = n * (eps_c^PW92(n) + H(t))
    t = |grad n| / (2 k_s n),  k_s = sqrt(4 k_F / pi)
    H = gamma * log(1 + beta_c/gamma * f1 / (1 + A f1))
    f1 = t^2 + A t^4
    A = beta_c / (gamma * (exp(-eps_c^PW92 / gamma) - 1))

with beta_c = 0.06672455060314922 and gamma = (1 - log 2)/pi^2. The
uniform-gas baseline is the Perdew-Wang 92 parameterization (the
"modified" constants, as in the PBE routine), not the Perdew-Zunger
parameterization used for LDA-PZ.

The potential is evaluated as the exact functional derivative

    v_xc(r) = d e / d n - div( d e / d|grad n| * grad n / |grad n| )

with the partial derivatives taken by central finite differences of
the analytic energy density (smooth; relative step 1e-6, so the
derivative error is ~1e-12) and the gradients and the divergence
computed on the FFT grid in reciprocal space.

The energy density vanishes for n <= 0 and the gradient correction is
dropped where |grad n| ~ 0 (there d e / d|grad n| ~ |grad n|).
"""

module PBE

using FFTW

using ..Constants: π
using ..Types: Lattice, PlaneWaveBasis, ElectronDensity
using ..XCFunctionals: lda_exchange_energy

export pbe_xc_density, pw92_correlation_energy,
       compute_pbe_energy, compute_pbe_potential, compute_pbe_xc

const KAPPA = 0.804
const BETA = 0.06672455060314922
const MU = BETA * π^2 / 3
const GAMMA = (1.0 - log(2.0)) / π^2

const PW92_A = 0.0310907
const PW92_ALPHA = 0.21370
const PW92_BETA = (7.5957, 3.5876, 1.6382, 0.49294)

"""
    Unpolarized Perdew-Wang 92 correlation energy per electron
    (the "modified" constants used by the PBE routine), Hartree.
    Valid for all r_s; behaves as -2 PW92_A (1 + ...) log(...) at
    small r_s.
"""
function pw92_correlation_energy(density::Float64)
    density <= 0.0 && return 0.0
    rs = (3.0 / (4π * density))^(1 / 3)
    q0 = -2.0 * PW92_A * (1.0 + PW92_ALPHA * rs^2)
    q1 = 2.0 * PW92_A * (PW92_BETA[1] * rs + PW92_BETA[2] * rs^2 +
                         PW92_BETA[3] * rs^3 + PW92_BETA[4] * rs^4)
    return q0 * log(1.0 + 1.0 / q1)
end

"""
    PBE exchange energy density (energy per volume, Hartree/Bohr^3)
    for density n and gradient magnitude g = |grad n| (Bohr^-4).
"""
function pbe_exchange_density(n::Float64, g::Float64)
    n <= 0.0 && return 0.0
    kf = (3π^2 * n)^(1 / 3)
    s = g / (2 * kf * n)
    fx = 1.0 + KAPPA - KAPPA / (1.0 + MU * s^2 / KAPPA)
    return n * lda_exchange_energy(n) * fx
end

"""
    PBE correlation energy density (energy per volume, Hartree/Bohr^3)
    for density n and gradient magnitude g = |grad n| (Bohr^-4).
"""
function pbe_correlation_density(n::Float64, g::Float64)
    n <= 0.0 && return 0.0
    ec = pw92_correlation_energy(n)
    # In the deep tail eps_c^PW92 underflows to -0.0, the gradient
    # correction vanishes there and the density reduces to n * eps_c.
    denom = exp(-ec / GAMMA) - 1.0
    denom <= 0.0 && return n * ec
    a = BETA / (GAMMA * denom)
    kf = (3π^2 * n)^(1 / 3)
    ks = sqrt(4kf / π)
    t = g / (2 * ks * n)
    t2 = t * t
    f1 = t2 + a * t2 * t2
    if !isfinite(a * f1) || isinf(f1)
        # Overflow limit: f1 / (1 + A f1) -> 1/A
        h = GAMMA * log(1.0 + BETA / (GAMMA * a))
    else
        h = GAMMA * log(1.0 + BETA / GAMMA * f1 / (1.0 + a * f1))
    end
    return n * (ec + h)
end

"""
    Total PBE xc energy density (per volume).
"""
function pbe_xc_density(n::Float64, g::Float64)
    return pbe_exchange_density(n, g) + pbe_correlation_density(n, g)
end

"""
    Cartesian components of the gradient of a real grid array,
    computed in reciprocal space with the unnormalized FFT convention:
    grad f(r) = (1/N) sum_G i G f_hat(G) exp(i G r).
"""
function grid_gradient(basis::PlaneWaveBasis, f::Array{Float64, 3})
    nx, ny, nz = basis.fft_size
    b1, b2, b3 = basis.lattice.b1, basis.lattice.b2, basis.lattice.b3
    fh = FFTW.fft(f)
    gx = zeros(eltype(fh), basis.fft_size)
    gy = zeros(eltype(fh), basis.fft_size)
    gz = zeros(eltype(fh), basis.fft_size)
    fx = fft_frequencies(nx)
    fy = fft_frequencies(ny)
    fz = fft_frequencies(nz)
    for i in 1:nx, j in 1:ny, k in 1:nz
        gcart = fx[i] * b1 + fy[j] * b2 + fz[k] * b3
        gx[i, j, k] = 1im * gcart[1] * fh[i, j, k]
        gy[i, j, k] = 1im * gcart[2] * fh[i, j, k]
        gz[i, j, k] = 1im * gcart[3] * fh[i, j, k]
    end
    return real.(FFTW.ifft(gx)), real.(FFTW.ifft(gy)), real.(FFTW.ifft(gz))
end

function fft_frequencies(n::Int)
    h = div(n, 2)
    return iseven(n) ? vcat(collect(0:h), collect(-h+1:-1)) :
                       vcat(collect(0:h), collect(-h:-1))
end

"""
    Divergence of a vector field given by its Cartesian component
    arrays, in the same reciprocal-space convention as grid_gradient.
"""
function grid_divergence(basis::PlaneWaveBasis,
                         wx::Array{Float64, 3}, wy::Array{Float64, 3},
                         wz::Array{Float64, 3})
    nx, ny, nz = basis.fft_size
    b1, b2, b3 = basis.lattice.b1, basis.lattice.b2, basis.lattice.b3
    wh_x = FFTW.fft(wx)
    wh_y = FFTW.fft(wy)
    wh_z = FFTW.fft(wz)
    out = zeros(ComplexF64, basis.fft_size)
    fx = fft_frequencies(nx)
    fy = fft_frequencies(ny)
    fz = fft_frequencies(nz)
    for i in 1:nx, j in 1:ny, k in 1:nz
        gcart = fx[i] * b1 + fy[j] * b2 + fz[k] * b3
        out[i, j, k] = 1im * (gcart[1] * wh_x[i, j, k] +
                              gcart[2] * wh_y[i, j, k] +
                              gcart[3] * wh_z[i, j, k])
    end
    return real.(FFTW.ifft(out))
end

"""
    PBE exchange-correlation energy for a grid density (Hartree).
"""
function compute_pbe_energy(density::ElectronDensity, basis::PlaneWaveBasis)
    volume = basis.lattice.volume
    n_grid = length(density.data)
    gx, gy, gz = grid_gradient(basis, density.data)
    ntask = Threads.nthreads()
    chunks = collect(Iterators.partition(1:n_grid, cld(n_grid, ntask)))
    partial = zeros(length(chunks))
    Threads.@threads for t in 1:length(chunks)
        s = 0.0
        for idx in chunks[t]
            n = density.data[idx]
            g = sqrt(gx[idx]^2 + gy[idx]^2 + gz[idx]^2)
            s += pbe_xc_density(n, g)
        end
        partial[t] = s
    end
    return sum(partial) * volume / n_grid
end

"""
    PBE exchange-correlation potential on the grid (Hartree), computed
    as the exact functional derivative of the energy via central finite
    differences of the analytic energy density.
"""
function compute_pbe_potential(density::ElectronDensity,
                               basis::PlaneWaveBasis)
    n_grid = length(density.data)
    gx, gy, gz = grid_gradient(basis, density.data)
    gmag = zeros(basis.fft_size)
    for idx in eachindex(density.data)
        gmag[idx] = sqrt(gx[idx]^2 + gy[idx]^2 + gz[idx]^2)
    end

    dfdn_grid = zeros(basis.fft_size)
    dfdg_grid = zeros(basis.fft_size)
    Threads.@threads for idx in 1:length(density.data)
        n = density.data[idx]
        g = gmag[idx]
        hn = 1e-6 * max(n, 1e-10)
        hg = 1e-6 * max(g, 1e-10)
        dfdn = (pbe_xc_density(n + hn, g) - pbe_xc_density(n - hn, g)) / (2hn)
        dfdg = (pbe_xc_density(n, g + hg) - pbe_xc_density(n, g - hg)) / (2hg)
        dfdn_grid[idx] = dfdn
        if g > 1e-12
            dfdg_grid[idx] = dfdg / g
        end
    end

    wx = dfdg_grid .* gx
    wy = dfdg_grid .* gy
    wz = dfdg_grid .* gz
    div = grid_divergence(basis, wx, wy, wz)
    return dfdn_grid .- div
end

"""
    PBE exchange-correlation energy and potential for a grid density.
    Returns (energy, potential) in Hartree, matching the interface of
    compute_lda_xc.
"""
function compute_pbe_xc(density::ElectronDensity, basis::PlaneWaveBasis)
    energy = compute_pbe_energy(density, basis)
    potential = compute_pbe_potential(density, basis)
    return energy, potential
end

end # module
