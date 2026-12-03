"""
Ewald summation of the ion-ion electrostatic energy.

For periodic systems with atomic (pseudo)ions, the electrostatic energy of
the ionic sublattice diverges term by term; it is made absolutely convergent
with the Ewald splitting

    1/r = erf(eta r)/r + erfc(eta r)/r

where the smooth erf part is summed in reciprocal space and the short-ranged
erfc part in real space. The result is the energy per unit cell of the array
of point charges z_a at positions R_a in a uniform compensating background
ensuring charge neutrality:

    E = (1/2) [ (4 pi/Omega) ( -(sum_a z_a)^2/(4 eta^2)
                               + sum_{G != 0} |S(G)|^2 exp(-G^2/4 eta^2)/G^2 )
              + sum_{i,j,R}' z_i z_j erfc(eta d)/d
              - (2 eta/sqrt(pi)) sum_a z_a^2 ]

with S(G) = sum_a z_a exp(i G.R_a) and the prime excluding the i = j, R = 0
self term. The splitting parameter eta is arbitrary; the default is chosen
as in DFTK to slightly favour the reciprocal sum.

For Gaussian-shaped GTH local pseudopotentials the point-charge Ewald energy
is not exactly the ion-ion energy consistent with the local potential: the
difference between the true Coulomb potential and the smooth Gaussian core,
interacting with the compensating background, contributes a constant

    E_psp = (4 pi N_e/Omega) sum_a [ z_a rloc_a^2/2
            + sqrt(pi/2) rloc_a^3 (c_1 + 3 c_2 + 15 c_3 + 105 c_4) ]

per unit cell, where N_e is the number of (valence) electrons. This follows
the Ewald + PspCorrection convention of DFTK (JuliaMolSim/DFTK.jl,
src/terms/ewald.jl and src/terms/psp_correction.jl).
"""

module Ewald

using LinearAlgebra

using ..Types: Lattice, DFTSystem
using ..Constants: π
using ..Pseudopotentials: load_gth, valence_electron_count

export ewald_energy, psp_energy_correction, ion_ion_energy,
       default_ewald_eta

"""
    Complementary error function, needed for the Ewald real-space sum.

    For small arguments the Maclaurin series of erf is used and erfc
    formed as 1 - erf (the cancellation is bounded because the Ewald
    cutoff keeps eta * d below ~7). For larger arguments erfc is obtained
    from the continued fraction of the upper incomplete gamma function
    Q(1/2, x^2) = erfc(x) * sqrt(pi) * exp(x^2) / x, evaluated with the
    modified Lentz algorithm. Machine precision on both branches.
"""
function _erfc(x::Float64)
    x < 0.0 && return 2.0 - _erfc(-x)
    if x < 2.0
        term = x
        s = x
        n = 0
        while true
            n += 1
            term *= -x * x * (2n - 1) / (n * (2n + 1))
            s += term
            abs(term) < 1e-18 * max(abs(s), 1.0) && break
        end
        return 1.0 - 2s / sqrt(π)
    else
        z = x * x
        a = 0.5
        tiny = 1e-300
        b = z + 1.0 - a
        c = 1.0 / tiny
        d = 1.0 / b
        h = d
        for i in 1:100
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            abs(d) < tiny && (d = tiny)
            c = b + an / c
            abs(c) < tiny && (c = tiny)
            d = 1.0 / d
            del = d * c
            h *= del
            abs(del - 1.0) < 1e-16 && break
        end
        return exp(-z + a * log(z)) * h / sqrt(π)
    end
end

"""
    Default Ewald splitting parameter eta for a lattice, following DFTK:
    a slight bias towards the reciprocal-space summation.
"""
function default_ewald_eta(lattice::Lattice)
    recip_norm = sqrt(sum(abs2, lattice.b1) + sum(abs2, lattice.b2) +
                      sum(abs2, lattice.b3)) / (2π)
    real_norm = sqrt(sum(abs2, lattice.a1) + sum(abs2, lattice.a2) +
                     sum(abs2, lattice.a3))
    return sqrt(sqrt(1.69 * recip_norm / real_norm)) / 2
end

"""
    Electrostatic (Ewald) energy per unit cell of point charges `charges`
    at Cartesian positions `positions` (Bohr) in a uniform compensating
    background. Hartree. The splitting parameter can be overridden with
    `eta`; the result is independent of it.
"""
function ewald_energy(lattice::Lattice, charges::Vector{Float64},
                      positions::Vector{Vector{Float64}};
                      eta::Union{Nothing, Float64}=nothing)
    isempty(charges) && return 0.0
    η = eta === nothing ? default_ewald_eta(lattice) : eta
    volume = lattice.volume
    n_atoms = length(charges)

    max_exp_arg = -log(eps(Float64)) + 5
    radius = sqrt(max_exp_arg) / η

    sum_recip = -(sum(charges)^2) / (4η^2)
    recip_bound = 2η * sqrt(max_exp_arg)
    gmax = [ceil(Int, recip_bound * norm([lattice.a1...]) / (2π)),
            ceil(Int, recip_bound * norm([lattice.a2...]) / (2π)),
            ceil(Int, recip_bound * norm([lattice.a3...]) / (2π))]
    for m1 in -gmax[1]:gmax[1], m2 in -gmax[2]:gmax[2], m3 in -gmax[3]:gmax[3]
        (m1 == 0 && m2 == 0 && m3 == 0) && continue
        gcart = m1 * lattice.b1 + m2 * lattice.b2 + m3 * lattice.b3
        g2 = dot(gcart, gcart)
        g2 > recip_bound^2 && continue
        sr = 0.0
        si = 0.0
        for a in 1:n_atoms
            phase = dot(gcart, positions[a])
            sr += charges[a] * cos(phase)
            si += charges[a] * sin(phase)
        end
        sum_recip += (sr^2 + si^2) * exp(-g2 / (4η^2)) / g2
    end
    sum_recip *= 4π / volume

    sum_real = -2η / sqrt(π) * sum(z -> z^2, charges)
    radius_sq = radius^2
    image_bound = [ceil(Int, radius / norm(lattice.a1)) + 1,
                   ceil(Int, radius / norm(lattice.a2)) + 1,
                   ceil(Int, radius / norm(lattice.a3)) + 1]
    for i in 1:n_atoms, j in 1:n_atoms
        for r1 in -image_bound[1]:image_bound[1],
                 r2 in -image_bound[2]:image_bound[2],
                 r3 in -image_bound[3]:image_bound[3]
            dvec = positions[i] - positions[j] -
                   r1 * lattice.a1 - r2 * lattice.a2 - r3 * lattice.a3
            d2 = dot(dvec, dvec)
            (d2 > radius_sq || d2 == 0.0) && continue
            dist = sqrt(d2)
            sum_real += charges[i] * charges[j] * _erfc(η * dist) / dist
        end
    end

    return (sum_recip + sum_real) / 2
end

"""
    Constant correction that makes the point-charge Ewald energy
    consistent with the Gaussian-shaped local GTH pseudopotentials
    interacting with the compensating background (the DFTK
    "PspCorrection" term). Hartree per unit cell.
"""
function psp_energy_correction(system::DFTSystem; functional::String="PADE")
    system.atomic_system === nothing && return 0.0
    basis = system.basis
    volume = basis.lattice.volume
    n_electrons = valence_electron_count(system; functional=functional)

    dc_sum = 0.0
    for atom in system.atomic_system.atoms
        pp = load_gth(system.atomic_system.species_names[atom.species_index],
                      functional)
        c = pp.cexp
        csum = 0.0
        length(c) >= 1 && (csum += c[1])
        length(c) >= 2 && (csum += 3c[2])
        length(c) >= 3 && (csum += 15c[3])
        length(c) >= 4 && (csum += 105c[4])
        dc_sum += pp.z_val * pp.rloc^2 / 2 + sqrt(π / 2) * pp.rloc^3 * csum
    end
    return 4π * dc_sum * n_electrons / volume
end

"""
    Total ion-ion energy of an atomic system: point-charge Ewald energy
    of the ionic valence charges plus the GTH consistency correction.
    Hartree per unit cell. Zero for jellium systems.
"""
function ion_ion_energy(system::DFTSystem; functional::String="PADE")
    system.atomic_system === nothing && return 0.0
    atomic = system.atomic_system
    pps = [load_gth(name, functional) for name in atomic.species_names]
    charges = Float64[pps[atom.species_index].z_val for atom in atomic.atoms]
    positions = [atom.position for atom in atomic.atoms]
    return ewald_energy(atomic.lattice, charges, positions) +
           psp_energy_correction(system; functional=functional)
end

end # module
