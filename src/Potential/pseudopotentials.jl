"""
GTH/HGH separable dual-space Gaussian pseudopotentials.

Implements the analytic form of Goedecker, Teter and Hutter (PRB 54, 1703
(1996)) and its relativistic generalization by Hartwigsen, Goedecker and
Hutter (PRB 58, 3641 (1998)):

Local part (real space):

    V_loc(r) = -Z_ion/r erf(r/(sqrt(2) r_loc))
               + exp(-(r/r_loc)^2/2) sum_i C_i (r/r_loc)^(2(i-1))

Fourier space (plane waves e^{iG.r}/sqrt(Omega)):

    V_loc(G) = -4 pi Z_ion/(Omega G^2) exp(-(G r_loc)^2/2)
               + sqrt(8 pi^3) r_loc^3/Omega exp(-(G r_loc)^2/2)
                 { C_1 + C_2(3-x) + C_3(15-10x+x^2) + C_4(105-105x+21x^2-x^3) }
    with x = (G r_loc)^2.

Nonlocal part: a sum over angular momentum channels l of separable
projectors with Gaussian radial functions. The bundled CP2K database
uses l = 0, 1, 2, 3 (the f channel, l = 3, always with a single
projector)

    p_i^l(r) = sqrt(2) r^(l+2(i-1)) exp(-r^2/(2 r_l^2)) /
               (r_l^(l+(4i-1)/2) sqrt(Gamma(l+(4i-1)/2)))

whose Fourier transforms are a Gaussian times a polynomial (HGH,
Eqs. 7-15). The angular dependence is handled through real cartesian
harmonics, so that summing over the 2l+1 components of each channel is
equivalent to the usual sum over spherical harmonics.

The parameters are read from `gth_pseudopotentials.dat`, which contains
the complete PADE and PBE sections of the CP2K GTH_POTENTIALS database,
verbatim (elements H through Rn and the actinides; Fr and Ra are not
provided upstream).

Convention: the G = 0 component of the local potential is dropped, which
is exact for charge-neutral unit cells (it cancels against the G = 0
Hartree and ion-ion terms). Ion-ion (Ewald) energies are not yet part
of the total energy.
"""

module Pseudopotentials

using LinearAlgebra
using FFTW

using ..Types: PlaneWaveBasis, DFTSystem, KPoint
using ..Constants: π

export GTHPseudopotential, load_gth, gth_vloc_G, projector_G,
       build_external_potential!, nonlocal_matrix, valence_electron_count,
       nonlocal_operators, apply_nonlocal!
export nonlocal_operators_kpoint, nonlocal_matrix_kpoint

"""
    A GTH/HGH pseudopotential for one element and one XC functional.

    Fields:
    - symbol: Element symbol (e.g. "Si")
    - name: Parameter set name (e.g. "GTH-PADE-q4")
    - z_val: Number of valence electrons
    - rloc: Local part Gaussian radius (Bohr)
    - cexp: Local polynomial coefficients C_1..C_4 (length 0..4)
    - channels: Vector of (l, r_l, h) with l the angular momentum, r_l
      the projector radius and h the symmetric nproj x nproj
      coefficient matrix
"""
struct GTHPseudopotential
    symbol::String
    name::String
    z_val::Int
    rloc::Float64
    cexp::Vector{Float64}
    channels::Vector{Tuple{Int, Float64, Matrix{Float64}}}
end

const GTH_DATA_FILE = joinpath(@__DIR__, "gth_pseudopotentials.dat")
const GTH_CACHE = Dict{Tuple{String, String}, GTHPseudopotential}()
const GTH_LOADED = Ref(false)

function _next_tokens(lines::Vector{SubString{String}}, state::Vector{Int})
    while state[1] <= length(lines)
        l = strip(lines[state[1]])
        state[1] += 1
        if !isempty(l) && !startswith(l, "#")
            return split(l)
        end
    end
    return nothing
end

"""
    Parse the bundled GTH parameter database into the cache.
"""
function _parse_database()
    empty!(GTH_CACHE)
    lines = split(read(GTH_DATA_FILE, String), '\n')
    state = [1]
    while state[1] <= length(lines)
        line = strip(lines[state[1]])
        state[1] += 1
        (isempty(line) || startswith(line, "#")) && continue
        toks = split(line)
        length(toks) < 2 && continue
        symbol = toks[1]
        name = toks[2]
        m = match(r"GTH-([A-Z]+)", name)
        m === nothing && continue
        functional = m.captures[1]
        is_default = any(t -> t == "GTH-$functional", toks[3:end])

        nelec = parse.(Int, _next_tokens(lines, state))
        t = _next_tokens(lines, state)
        t === nothing && break
        rloc = parse(Float64, t[1])
        nexp = parse(Int, t[2])
        cexp = parse.(Float64, t[3:2+nexp])
        nprj = parse(Int, _next_tokens(lines, state)[1])
        channels = Tuple{Int, Float64, Matrix{Float64}}[]
        for l in 0:(nprj - 1)
            t = _next_tokens(lines, state)
            while length(t) < 2
                t = vcat(t, _next_tokens(lines, state))
            end
            r_l = parse(Float64, t[1])
            nproj = parse(Int, t[2])
            need = nproj * (nproj + 1) ÷ 2
            vals = parse.(Float64, t[3:end])
            while length(vals) < need
                vals = vcat(vals, parse.(Float64, _next_tokens(lines, state)))
            end
            h = Matrix{Float64}(undef, nproj, nproj)
            k = 1
            for a in 1:nproj, b in a:nproj
                h[a, b] = vals[k]
                h[b, a] = vals[k]
                k += 1
            end
            push!(channels, (l, r_l, h))
        end

        pp = GTHPseudopotential(symbol, name, sum(nelec), rloc, cexp, channels)
        key = (symbol, functional)
        if is_default || !haskey(GTH_CACHE, key)
            GTH_CACHE[key] = pp
        end
    end
    GTH_LOADED[] = true
    return GTH_CACHE
end

"""
    Load the GTH pseudopotential for an element and XC functional.

    Args:
    - symbol: Element symbol (e.g. "Si")
    - functional: "PADE" (LDA) or "PBE"

    Returns:
    - GTHPseudopotential

    Throws:
    - ErrorException if no parameter set is available
"""
function load_gth(symbol::String, functional::String="PADE")::GTHPseudopotential
    GTH_LOADED[] || _parse_database()
    sym = uppercasefirst(lowercase(symbol))
    key = (sym, uppercase(functional))
    haskey(GTH_CACHE, key) || error(
        "No GTH $functional pseudopotential available for element '$symbol'")
    return GTH_CACHE[key]
end

"""
    Fourier transform of the local part for one ion (HGH Eq. 5),
    Hartree. The divergent G = 0 Coulomb term is returned as 0
    (charge-neutral cell convention).
"""
function gth_vloc_G(pp::GTHPseudopotential, g2::Float64, volume::Float64)::Float64
    g2 <= 0.0 && return 0.0
    x = g2 * pp.rloc^2
    gauss = exp(-x / 2)
    coulomb = -4π * pp.z_val / (volume * g2) * gauss
    poly = 0.0
    c = pp.cexp
    length(c) >= 1 && (poly += c[1])
    length(c) >= 2 && (poly += c[2] * (3 - x))
    length(c) >= 3 && (poly += c[3] * (15 - 10x + x^2))
    length(c) >= 4 && (poly += c[4] * (105 - 105x + 21x^2 - x^3))
    return coulomb + sqrt(8π^3) * pp.rloc^3 / volume * gauss * poly
end

"""
    Radial part p_i^l(G) of the Fourier transformed projectors
    (HGH Eqs. 7-15), Hartree. Only the cases present in the bundled
    database (l <= 3, i <= 3, with l = 3 restricted to i = 1) are
    implemented.
"""
function projector_radial_G(l::Int, i::Int, g::Float64, r_l::Float64,
                            volume::Float64)::Float64
    x = (g * r_l)^2
    gauss = exp(-x / 2)
    p54 = π^(5 / 4) / sqrt(volume)
    if l == 0
        if i == 1
            return 4 * sqrt(2r_l^3) * p54 * gauss
        elseif i == 2
            return 8 * sqrt(2r_l^3 / 15) * p54 * (3 - x) * gauss
        elseif i == 3
            return 16 * sqrt(2r_l^3 / 105) * p54 * (15 - 10x + x^2) / 3 * gauss
        end
    elseif l == 1
        if i == 1
            return 8 * sqrt(r_l^5 / 3) * p54 * g * gauss
        elseif i == 2
            return 16 * sqrt(r_l^5 / 105) * p54 * g * (5 - x) * gauss
        elseif i == 3
            return 32 * sqrt(r_l^5 / 1155) * p54 * g * (35 - 14x + x^2) / 3 * gauss
        end
    elseif l == 2
        if i == 1
            return 8 * sqrt(2r_l^7 / 15) * p54 * g^2 * gauss
        elseif i == 2
            return 16 * sqrt(2r_l^7 / 105) * p54 * g^2 * (7 - x) / 3 * gauss
        end
    elseif l == 3
        if i == 1
            return 16 * sqrt(r_l^9 / 105) * p54 * g^3 * gauss
        end
    end
    error("GTH projector Fourier transform not implemented for l=$l, i=$i")
end

"""
    Number of cartesian components for angular momentum l.
"""
n_cartesian(l::Int) = 2l + 1

"""
    Evaluate the 2l+1 real angular harmonics for the direction
    (gx, gy, gz), normalized such that
    sum_alpha A_l,alpha(g) A_l,alpha(g') = (2l+1)/(4 pi) P_l(g.g').
    l <= 2 uses cartesian harmonics, l = 3 uses real spherical
    harmonics; both satisfy the same addition theorem, which is all
    the rotationally-invariant Kleinman-Bylander form requires.
    Only l <= 3 is implemented.
"""
function cartesian_harmonics(l::Int, gx::Float64, gy::Float64, gz::Float64)
    if l == 0
        return Float64[1 / sqrt(4π)]
    elseif l == 1
        g = sqrt(gx^2 + gy^2 + gz^2)
        g > 0 || return zeros(3)
        return sqrt(3 / 4π) .* [gx / g, gy / g, gz / g]
    elseif l == 2
        g2 = gx^2 + gy^2 + gz^2
        g2 > 0 || return zeros(5)
        return [
            sqrt(5 / 16π) * (3gz^2 - g2) / g2,
            sqrt(15 / 4π) * gx * gz / g2,
            sqrt(15 / 4π) * gy * gz / g2,
            sqrt(15 / 16π) * (gx^2 - gy^2) / g2,
            sqrt(15 / 4π) * gx * gy / g2,
        ]
    elseif l == 3
        g2 = gx^2 + gy^2 + gz^2
        g2 > 0 || return zeros(7)
        g3 = g2 * sqrt(g2)
        return [
            sqrt(35 / 32π) * gx * (gx^2 - 3gy^2) / g3,
            sqrt(105 / 4π) * gx * gy * gz / g3,
            sqrt(21 / 32π) * gy * (5gz^2 - g2) / g3,
            sqrt(7 / 16π) * gz * (5gz^2 - 3g2) / g3,
            sqrt(21 / 32π) * gx * (5gz^2 - g2) / g3,
            sqrt(105 / 16π) * gz * (gx^2 - gy^2) / g3,
            sqrt(35 / 32π) * gy * (3gx^2 - gy^2) / g3,
        ]
    end
    error("Cartesian harmonics not implemented for l=$l")
end

"""
    Plane wave matrix elements of one projector of one atom:
    <G|beta_{a,l,alpha,i}> = (-i)^l p_i^l(|G|) A_{l,alpha}(G_hat)
                             exp(-i G.R_a)
"""
function projector_G(pp::GTHPseudopotential, channel::Int, i::Int,
                     gcart::Vector{Float64}, atom_pos::Vector{Float64},
                     volume::Float64)
    l, r_l, _ = pp.channels[channel]
    g = sqrt(gcart[1]^2 + gcart[2]^2 + gcart[3]^2)
    p = projector_radial_G(l, i, g, r_l, volume)
    A = cartesian_harmonics(l, gcart[1], gcart[2], gcart[3])
    phase = exp(-1im * dot(gcart, atom_pos))
    return [(-1im)^l * p * A[α] * phase for α in 1:n_cartesian(l)]
end

"""
    Cartesian G vectors (Bohr^-1) for all basis G vectors as an
    (n_g x 3) matrix.
"""
function basis_g_vectors(basis::PlaneWaveBasis)
    ng = basis.n_g
    b1, b2, b3 = basis.lattice.b1, basis.lattice.b2, basis.lattice.b3
    gc = Array{Float64, 2}(undef, ng, 3)
    for i in 1:ng
        g = basis.g_vectors[i]
        gc[i, 1] = g[1] * b1[1] + g[2] * b2[1] + g[3] * b3[1]
        gc[i, 2] = g[1] * b1[2] + g[2] * b2[2] + g[3] * b3[2]
        gc[i, 3] = g[1] * b1[3] + g[2] * b2[3] + g[3] * b3[3]
    end
    return gc
end

"""
    Build the local ionic potential on the real-space FFT grid and store
    it in system.potential.external.

    V_ext(r) = sum_a V_loc^{species(a)}(r - R_a), evaluated as
    (1/Omega) sum_G V_ext(G) exp(iG.r) with the G = 0 term dropped
    (charge-neutral convention). Jellium systems keep V_ext = 0.

    Args:
    - system: DFTSystem
    - functional: GTH parameter set ("PADE" or "PBE")
"""
function build_external_potential!(system::DFTSystem;
                                   functional::String="PADE")
    fill!(system.potential.external, 0.0)
    (system.atomic_system === nothing || !(system.basis isa PlaneWaveBasis)) &&
        return system.potential.external

    basis = system.basis
    nx, ny, nz = basis.fft_size
    volume = basis.lattice.volume
    ngrid = nx * ny * nz

    atomic = system.atomic_system
    pps = [load_gth(name, functional) for name in atomic.species_names]

    b1, b2, b3 = basis.lattice.b1, basis.lattice.b2, basis.lattice.b3
    vext_g = zeros(ComplexF64, nx, ny, nz)
    cis = CartesianIndices((nx, ny, nz))
    atoms = atomic.atoms
    frequencies = [[i <= n ÷ 2 + 1 ? i - 1 : i - 1 - n for i in 1:n]
                   for n in (nx, ny, nz)]

    Threads.@threads for idx in 1:(nx * ny * nz)
        ci = cis[idx]
        gi = frequencies[1][ci[1]]
        gj = frequencies[2][ci[2]]
        gk = frequencies[3][ci[3]]
        gcart = gi * b1 + gj * b2 + gk * b3
        g2 = gcart[1]^2 + gcart[2]^2 + gcart[3]^2
        g2 > 0 || continue
        acc = 0.0 + 0.0im
        for atom in atoms
            pp = pps[atom.species_index]
            acc += gth_vloc_G(pp, g2, volume) *
                   exp(-1im * dot(gcart, atom.position))
        end
        vext_g[idx] = acc
    end

    # The stored grid values are (1/Omega) * V(G); the real-space
    # potential is V(r) = sum_G [V(G)/Omega] exp(iG.r) = N * ifft(...)
    vext_r = FFTW.ifft(vext_g)
    vext_r .*= ngrid
    system.potential.external .= real.(vext_r)
    return system.potential.external
end

"""
    Precomputed Kleinman-Bylander projector blocks for all atoms and
    channels: a vector of (B, h) pairs, where B holds the plane-wave
    matrix elements of the projectors of one atom and one angular
    momentum channel,

        B[i, k, alpha] = <G_i|beta_{a,l,alpha,k}>

    and h is the symmetric coefficient matrix of that channel. Returns
    nothing when the system has no atoms or no nonlocal projectors.

    Args:
    - system: DFTSystem
    - functional: GTH parameter set ("PADE" or "PBE")
"""
function nonlocal_operators(system::DFTSystem; functional::String="PADE")
    (system.atomic_system === nothing || !(system.basis isa PlaneWaveBasis)) &&
        return nothing
    atomic = system.atomic_system
    basis = system.basis
    pps = [load_gth(name, functional) for name in atomic.species_names]
    any(pp -> !isempty(pp.channels), pps) || return nothing

    volume = basis.lattice.volume
    ng = basis.n_g
    gc = basis_g_vectors(basis)
    gnorm = [sqrt(gc[i, 1]^2 + gc[i, 2]^2 + gc[i, 3]^2) for i in 1:ng]

    blocks = Tuple{Array{ComplexF64, 3}, Matrix{Float64}}[]
    for atom in atomic.atoms
        pp = pps[atom.species_index]
        pos = atom.position
        for (l, r_l, h) in pp.channels
            nproj = size(h, 1)
            nproj == 0 && continue
            ncomp = n_cartesian(l)
            B = Array{ComplexF64, 3}(undef, ng, nproj, ncomp)
            for i in 1:ng
                p = [projector_radial_G(l, k, gnorm[i], r_l, volume)
                     for k in 1:nproj]
                A = cartesian_harmonics(l, gc[i, 1], gc[i, 2], gc[i, 3])
                phase = exp(-1im * dot(gc[i, :], pos))
                for k in 1:nproj, α in 1:ncomp
                    B[i, k, α] = (-1im)^l * p[k] * A[α] * phase
                end
            end
            push!(blocks, (B, h))
        end
    end
    return blocks
end

"""
    Apply the nonlocal pseudopotential to a block of orbitals and
    accumulate the result, without ever forming the dense n_g x n_g
    matrix:

        out += V_nl X = sum_a sum_l sum_alpha B^l_alpha h^l (B^l_alpha)' X

    Args:
    - out: Accumulator (n_g x n_bands); on entry it typically holds
      (T + V_loc) X
    - X: Input block (n_g x n_bands)
    - nlo: Projector blocks from nonlocal_operators
"""
function apply_nonlocal!(out::AbstractMatrix{ComplexF64},
                         X::AbstractMatrix{ComplexF64}, nlo)
    for (B, h) in nlo
        ncomp = size(B, 3)
        for α in 1:ncomp
            Bα = view(B, :, :, α)
            mul!(out, Bα, h * (Bα' * X), 1.0, 1.0)
        end
    end
    return out
end

"""
    Nonlocal pseudopotential matrix over the basis G vectors:

    V_nl[i,j] = sum_a sum_l sum_{k,k'} sum_alpha
                <G_i|beta_{a,l,alpha,k}> h_{k k'}^l <beta_{a,l,alpha,k'}|G_j>

    Returns a Hermitian n_g x n_g matrix, or nothing when the system has
    no atoms or no nonlocal projectors (H, He, Li, Be are purely local).
    Only practical for a few thousand G-vectors; the matrix-free
    alternative is nonlocal_operators + apply_nonlocal!.
"""
function nonlocal_matrix(system::DFTSystem; functional::String="PADE")
    nlo = nonlocal_operators(system; functional=functional)
    nlo === nothing && return nothing
    ng = system.basis.n_g
    Vnl = zeros(ComplexF64, ng, ng)
    apply_nonlocal!(Vnl, Matrix{ComplexF64}(I, ng, ng), nlo)
    return Hermitian((Vnl + Vnl') ./ 2)
end

"""
    Kleinman-Bylander projector blocks at a k-point.

    Same construction as nonlocal_operators, but the projectors are
    evaluated at the shifted plane waves G+k: the radial part at
    |G+k|, the cartesian harmonic in the direction of G+k, and the
    structural phase exp(-i(G+k).R_a). Rows run over the k-point's own
    plane-wave set. Returns nothing when the system has no nonlocal
    projectors.

    Args:
    - system: DFTSystem with an AtomicSystem
    - kpoint: KPoint (its plane-wave set defines the rows)
    - functional: GTH parameter set ("PADE" or "PBE")
"""
function nonlocal_operators_kpoint(system::DFTSystem, kpoint::KPoint;
                                    functional::String="PADE")
    (system.atomic_system === nothing || !(system.basis isa PlaneWaveBasis)) &&
        return nothing
    atomic = system.atomic_system
    pps = [load_gth(name, functional) for name in atomic.species_names]
    any(pp -> !isempty(pp.channels), pps) || return nothing

    lattice = system.basis.lattice
    volume = lattice.volume
    kcart = kpoint.coordinate[1] * lattice.b1 +
            kpoint.coordinate[2] * lattice.b2 +
            kpoint.coordinate[3] * lattice.b3
    ng = kpoint.n_g

    blocks = Tuple{Array{ComplexF64, 3}, Matrix{Float64}}[]
    for atom in atomic.atoms
        pp = pps[atom.species_index]
        pos = atom.position
        for (l, r_l, h) in pp.channels
            nproj = size(h, 1)
            nproj == 0 && continue
            ncomp = n_cartesian(l)
            B = Array{ComplexF64, 3}(undef, ng, nproj, ncomp)
            for i in 1:ng
                g = kpoint.g_indices[i]
                gx = g[1] * lattice.b1[1] + g[2] * lattice.b2[1] +
                     g[3] * lattice.b3[1] + kcart[1]
                gy = g[1] * lattice.b1[2] + g[2] * lattice.b2[2] +
                     g[3] * lattice.b3[2] + kcart[2]
                gz = g[1] * lattice.b1[3] + g[2] * lattice.b2[3] +
                     g[3] * lattice.b3[3] + kcart[3]
                gnorm = sqrt(gx^2 + gy^2 + gz^2)
                p = [projector_radial_G(l, kk, gnorm, r_l, volume)
                     for kk in 1:nproj]
                A = cartesian_harmonics(l, gx, gy, gz)
                phase = exp(-1im * (gx * pos[1] + gy * pos[2] + gz * pos[3]))
                for kk in 1:nproj, α in 1:ncomp
                    B[i, kk, α] = (-1im)^l * p[kk] * A[α] * phase
                end
            end
            push!(blocks, (B, h))
        end
    end
    return blocks
end

"""
    Dense nonlocal pseudopotential matrix at a k-point, the k-point
    analogue of nonlocal_matrix. Returns a Hermitian n_g(k) x n_g(k)
    matrix or nothing.
"""
function nonlocal_matrix_kpoint(system::DFTSystem, kpoint::KPoint;
                                 functional::String="PADE")
    nlo = nonlocal_operators_kpoint(system, kpoint; functional=functional)
    nlo === nothing && return nothing
    ng = kpoint.n_g
    Vnl = zeros(ComplexF64, ng, ng)
    apply_nonlocal!(Vnl, Matrix{ComplexF64}(I, ng, ng), nlo)
    return Hermitian((Vnl + Vnl') ./ 2)
end

"""
    Number of electrons under the pseudopotential description (sum of
    z_val over all atoms). Falls back to system.electrons for jellium.
"""
function valence_electron_count(system::DFTSystem; functional::String="PADE")
    system.atomic_system === nothing && return system.electrons
    atomic = system.atomic_system
    pps = [load_gth(name, functional) for name in atomic.species_names]
    return sum(pps[atom.species_index].z_val for atom in atomic.atoms)
end

end # module Pseudopotentials
