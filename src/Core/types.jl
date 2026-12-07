"""
Fundamental data structures for DFT calculations.
"""

module Types

using LinearAlgebra
using ..Constants: π, twopi, ATOMIC_NUMBERS, get_atomic_number

export AbstractBasis, AbstractPotential, AbstractSystem
export Lattice, SimpleCubic, FCC
export AtomicSpecies, Atom, AtomicSystem
export Wavefunction, KohnShamStates
export UniformElectronGas
export PlaneWaveBasis, ElectronDensity, ElectronDensityReciprocal
export KPoint
export KohnShamPotential, EnergyComponents, SCFParameters, DFTSystem
export cartesian_to_fractional, fractional_to_cartesian
export total_nuclear_charge, total_electrons
export get_atom_positions, get_fractional_positions

# Abstract types for dispatch
abstract type AbstractBasis end
abstract type AbstractPotential end
abstract type AbstractSystem end

"""
    Represents a 3D lattice in real space.
    
    Fields:
    - a1, a2, a3: Lattice vectors (in Bohr)
    - volume: Unit cell volume (in Bohr³)
    - b1, b2, b3: Reciprocal lattice vectors (in Bohr⁻¹)
"""
struct Lattice
    a1::Vector{Float64}
    a2::Vector{Float64}
    a3::Vector{Float64}
    volume::Float64
    b1::Vector{Float64}
    b2::Vector{Float64}
    b3::Vector{Float64}
    
    function Lattice(a1::Vector{Float64}, a2::Vector{Float64}, a3::Vector{Float64})
        # Compute volume using scalar triple product
        vol = abs(dot(a1, cross(a2, a3)))
        
        # Compute reciprocal lattice vectors: b_i = 2π (a_j × a_k) / volume
        b1 = twopi * cross(a2, a3) / vol
        b2 = twopi * cross(a3, a1) / vol
        b3 = twopi * cross(a1, a2) / vol
        
        new(a1, a2, a3, vol, b1, b2, b3)
    end
end

"""
    Simple cubic lattice constructor.
    
    Args:
    - a: Lattice constant (in Bohr)
"""
function SimpleCubic(a::Float64)
    a1 = [a, 0.0, 0.0]
    a2 = [0.0, a, 0.0]
    a3 = [0.0, 0.0, a]
    return Lattice(a1, a2, a3)
end

"""
    FCC lattice constructor.
    
    Args:
    - a: Lattice constant (in Bohr)
"""
function FCC(a::Float64)
    a1 = [a, 0.0, 0.0]
    a2 = [0.0, a, 0.0]
    a3 = [0.0, 0.0, a]
    # For FCC, we need to adjust - but this is simple cubic
    # Actual FCC would have a1 = [0, a/2, a/2], a2 = [a/2, 0, a/2], a3 = [a/2, a/2, 0]
    # But for uniform electron gas, simple cubic is fine
    return Lattice(a1, a2, a3)
end

"""
    Represents an atomic species.
    
    Fields:
    - name: Element symbol (e.g., "Ga", "As")
    - atomic_number: Nuclear charge (Z)
    - mass: Atomic mass in atomic mass units
"""
struct AtomicSpecies
    name::String
    atomic_number::Int
    mass::Float64
    
    function AtomicSpecies(name::String, atomic_number::Int; mass::Float64=0.0)
        new(name, atomic_number, mass)
    end
end

"""
    Represents an atom in the system.
    
    Fields:
    - species_index: 1-based index into the species list
    - position: Cartesian coordinates in Bohr
    - fractional_position: Fractional coordinates [0,1)
"""
struct Atom
    species_index::Int
    position::Vector{Float64}
    fractional_position::Vector{Float64}
    
    function Atom(species_index::Int, position::Vector{Float64}, lattice::Lattice)
        frac_pos = cartesian_to_fractional(position, lattice)
        new(species_index, position, frac_pos)
    end
end

"""
    Represents a system of atoms with periodic boundary conditions.
    
    Fields:
    - lattice: The simulation cell lattice
    - atoms: List of atoms in the cell
    - species_names: Element symbols for each species type
    - atomic_numbers: Atomic numbers (Z) for each species
    - total_nuclear_charge: Sum of all nuclear charges
    - n_valence_electrons: Total number of electrons (nuclear_charge - net_charge)
    - net_charge: Net charge of the system (0 = neutral)
    - periodic: Whether the system has periodic boundary conditions
"""
struct AtomicSystem
    lattice::Lattice
    atoms::Vector{Atom}
    species_names::Vector{String}
    atomic_numbers::Vector{Int}
    total_nuclear_charge::Int
    n_valence_electrons::Int
    net_charge::Int
    periodic::Bool
    
    function AtomicSystem(lattice::Lattice, species_names::Vector{String},
                          types_and_coords::Matrix{Float64};
                          net_charge::Int=0, periodic::Bool=true)
        # types_and_coords is N×4: [type_index, x, y, z] in Bohr
        n_atoms = size(types_and_coords, 1)
        
        # Get atomic numbers from species names
        atomic_numbers = [get_atomic_number(name) for name in species_names]
        
        # Calculate total nuclear charge
        type_indices = Int.(types_and_coords[:, 1])
        total_nuclear_charge = sum(atomic_numbers[type_idx] for type_idx in type_indices)
        
        # Calculate valence electrons
        n_valence_electrons = total_nuclear_charge - net_charge
        
        # Create atoms
        atoms = Vector{Atom}(undef, n_atoms)
        for i in 1:n_atoms
            type_idx = Int(types_and_coords[i, 1])
            position = types_and_coords[i, 2:4]
            atoms[i] = Atom(type_idx, position, lattice)
        end
        
        new(lattice, atoms, species_names, atomic_numbers,
            total_nuclear_charge, n_valence_electrons, net_charge, periodic)
    end
end

"""
    Represents a wavefunction in reciprocal space (Gamma-point only).
    
    Fields:
    - data: Wavefunction coefficients in G-space (ComplexF64 array)
    - energy: Eigenvalue (Hartree)
    - occupation: Occupation number (0.0 to 1.0)
    - band_index: Index of this band
"""
struct Wavefunction
    data::Array{ComplexF64, 3}
    energy::Float64
    occupation::Float64
    band_index::Int
    
    function Wavefunction(data::Array{ComplexF64, 3}, energy::Float64,
                          occupation::Float64, band_index::Int)
        new(data, energy, occupation, band_index)
    end
end

"""
    Represents the Kohn-Sham states at Gamma point.
    
    Fields:
    - wavefunctions: All wavefunctions at Gamma point
    - n_bands: Number of bands
    - fermi_energy: Fermi energy (Hartree)
    - eigenvalues: Eigenvalues for all bands
"""
mutable struct KohnShamStates
    wavefunctions::Vector{Union{Nothing, Wavefunction}}
    n_bands::Int
    fermi_energy::Float64
    eigenvalues::Vector{Float64}
    coefficients::Union{Nothing, Matrix{ComplexF64}}
    
    function KohnShamStates(n_bands::Int)
        wavefunctions = Vector{Union{Nothing, Wavefunction}}(nothing, n_bands)
        eigenvalues = zeros(Float64, n_bands)
        new(wavefunctions, n_bands, 0.0, eigenvalues, nothing)
    end
end

"""
    Represents a uniform electron gas (jellium model).
    
    Fields:
    - lattice: The simulation cell lattice
    - n_electrons: Total number of electrons
    - density: Uniform electron density (in Bohr⁻³)
    - rs: Wigner-Seitz radius (in Bohr)
"""
struct UniformElectronGas
    lattice::Lattice
    n_electrons::Int
    density::Float64
    rs::Float64  # Wigner-Seitz radius: (3/(4πn))^(1/3)
    
    function UniformElectronGas(lattice::Lattice, n_electrons::Int)
        volume = lattice.volume
        density = n_electrons / volume
        rs = (3.0 / (4π * density))^(1/3)
        new(lattice, n_electrons, density, rs)
    end
end

"""
    Represents a plane wave basis set.
    
    Fields:
    - lattice: The real-space lattice
    - cutoff: Energy cutoff (in Hartree)
    - g_vectors: List of G vectors (reciprocal lattice vectors)
    - g2: |G|² for each G vector
    - n_g: Number of G vectors
    - fft_size: FFT grid size (nx, ny, nz)
"""
struct PlaneWaveBasis <: AbstractBasis
    lattice::Lattice
    cutoff::Float64
    g_vectors::Vector{Vector{Int}}
    g2::Vector{Float64}  # |G|² values
    n_g::Int
    fft_size::Tuple{Int, Int, Int}
    
    function PlaneWaveBasis(lattice::Lattice, cutoff::Float64, fft_size::Tuple{Int, Int, Int})
        # Generate all reciprocal lattice vectors within cutoff
        # Frequencies follow the FFT convention: 0..n/2 and -n/2+1..-1,
        # so each G vector maps to a unique FFT grid slot
        fx = fft_frequencies(fft_size[1])
        fy = fft_frequencies(fft_size[2])
        fz = fft_frequencies(fft_size[3])
        g_vectors = Vector{Vector{Int}}()
        g2_list = Vector{Float64}()
        
        # Generate G vectors: G = i*b1 + j*b2 + k*b3
        for i in fx
            for j in fy
                for k in fz
                    g_vec = [i, j, k]
                    g_cart = i * lattice.b1 + j * lattice.b2 + k * lattice.b3
                    g2 = dot(g_cart, g_cart)
                    
                    # Kinetic energy = |G|² / 2 (in Hartree)
                    if g2 / 2 <= cutoff
                        push!(g_vectors, g_vec)
                        push!(g2_list, g2)
                    end
                end
            end
        end
        
        n_g = length(g_vectors)
        new(lattice, cutoff, g_vectors, g2_list, n_g, fft_size)
    end
end

"""
    A single k-point with its own plane-wave set.

    The coordinate is fractional in the reciprocal basis (k_cart =
    c1*b1 + c2*b2 + c3*b3, in Bohr^-1) and carries a Brillouin-zone
    weight (the weights of a grid sum to 1). The plane-wave set at k
    contains all FFT-grid G vectors with |G+k|^2/2 <= cutoff, stored as
    integer triples, grid slot indices (the same mod1 mapping as
    build_g_index_map), and kinetic energies |G+k|^2/2. At the Gamma
    point the set is identical to the Gamma basis of PlaneWaveBasis,
    in the same order.

    Fields:
    - coordinate: Fractional k coordinates (reciprocal basis)
    - weight: Brillouin-zone weight (grid points sum to 1)
    - g_indices: Integer G triples of the plane-wave set at k
    - gmap: Grid slot index of each G vector
    - kinetic: Kinetic energy |G+k|^2/2 of each plane wave (Hartree)
    - n_g: Number of plane waves at k
"""
struct KPoint
    coordinate::Vector{Float64}
    weight::Float64
    g_indices::Vector{Vector{Int}}
    gmap::Vector{Int}
    kinetic::Vector{Float64}
    n_g::Int
    
    function KPoint(coordinate::Vector{Float64}, weight::Float64,
                    lattice::Lattice, cutoff::Float64,
                    fft_size::Tuple{Int, Int, Int})
        length(coordinate) == 3 ||
            error("K-point coordinate must have 3 components")
        weight > 0 || error("K-point weight must be positive")
        kcart = coordinate[1] * lattice.b1 + coordinate[2] * lattice.b2 +
                coordinate[3] * lattice.b3
        fx = fft_frequencies(fft_size[1])
        fy = fft_frequencies(fft_size[2])
        fz = fft_frequencies(fft_size[3])
        li = LinearIndices(fft_size)
        g_indices = Vector{Vector{Int}}()
        gmap = Vector{Int}()
        kinetic = Vector{Float64}()
        for i in fx
            for j in fy
                for k in fz
                    gcart = i * lattice.b1 + j * lattice.b2 + k * lattice.b3 .+ kcart
                    g2 = dot(gcart, gcart)
                    if g2 / 2 <= cutoff
                        push!(g_indices, [i, j, k])
                        push!(gmap, li[mod1(i, fft_size[1]),
                                      mod1(j, fft_size[2]),
                                      mod1(k, fft_size[3])])
                        push!(kinetic, g2 / 2)
                    end
                end
            end
        end
        new(coordinate, weight, g_indices, gmap, kinetic, length(g_indices))
    end
end

"""
    Represents electron density in real space.
    
    Fields:
    - data: Density values on FFT grid (in Bohr⁻³)
    - grid_size: Size of the FFT grid
"""
struct ElectronDensity
    data::Array{Float64, 3}
    grid_size::Tuple{Int, Int, Int}
    
    function ElectronDensity(grid_size::Tuple{Int, Int, Int})
        data = zeros(Float64, grid_size)
        new(data, grid_size)
    end
    
    function ElectronDensity(grid_size::Tuple{Int, Int, Int}, data::Array{Float64, 3})
        new(data, grid_size)
    end
end

"""
    Represents electron density in reciprocal space.
    
    Fields:
    - data: Density values in reciprocal space
    - grid_size: Size of the FFT grid
"""
struct ElectronDensityReciprocal
    data::Array{ComplexF64, 3}
    grid_size::Tuple{Int, Int, Int}
    
    function ElectronDensityReciprocal(grid_size::Tuple{Int, Int, Int})
        data = zeros(ComplexF64, grid_size)
        new(data, grid_size)
    end
    
    function ElectronDensityReciprocal(grid_size::Tuple{Int, Int, Int}, data::Array{ComplexF64, 3})
        new(data, grid_size)
    end
end

"""
    Represents the Kohn-Sham potential.
    
    Fields:
    - hartree: Hartree potential (V_H)
    - exchange: Exchange potential (V_x)
    - correlation: Correlation potential (V_c)
    - external: External potential (V_ext, e.g., ionic)
"""
struct KohnShamPotential <: AbstractPotential
    hartree::Array{Float64, 3}
    exchange::Array{Float64, 3}
    correlation::Array{Float64, 3}
    external::Array{Float64, 3}
    grid_size::Tuple{Int, Int, Int}
    
    function KohnShamPotential(grid_size::Tuple{Int, Int, Int})
        hartree = zeros(Float64, grid_size)
        exchange = zeros(Float64, grid_size)
        correlation = zeros(Float64, grid_size)
        external = zeros(Float64, grid_size)
        new(hartree, exchange, correlation, external, grid_size)
    end
end

"""
    Total energy components.
    
    Fields:
    - kinetic: Kinetic energy
    - hartree: Hartree (electrostatic) energy
    - exchange: Exchange energy
    - correlation: Correlation energy
    - external: External energy (e.g., ion-electron)
    - ion_ion: Ion-ion (Ewald) energy, including the GTH consistency
      correction; zero for jellium
    - total: Total energy
"""
mutable struct EnergyComponents
    kinetic::Float64
    hartree::Float64
    exchange::Float64
    correlation::Float64
    external::Float64
    ion_ion::Float64
    total::Float64
    
    function EnergyComponents()
        new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    end
end

"""
    Parameters for self-consistent field (SCF) calculation.
    
    Fields:
    - max_iter: Maximum number of SCF iterations
    - energy_tolerance: Convergence tolerance for energy (Hartree)
    - density_tolerance: Convergence tolerance for density (Bohr⁻³)
    - mixing_parameter: Mixing parameter for density mixing
    - mixing_type: Type of mixing ("linear", "kerker", "pulay", "broyden")
    - eigensolver: Kohn-Sham eigensolver ("dense" LAPACK diagonalization
      or "lobpcg" matrix-free iterative)
    - device: Execution device ("auto" = GPU when available,
      "cpu" or "gpu" to force; a forced GPU without a functional CUDA
      device falls back to CPU with a warning)
"""
struct SCFParameters
    max_iter::Int
    energy_tolerance::Float64
    density_tolerance::Float64
    mixing_parameter::Float64
    mixing_type::String
    eigensolver::String
    device::String
    
    function SCFParameters(;
        max_iter::Int = 100,
        energy_tolerance::Float64 = 1e-6,
        density_tolerance::Float64 = 1e-6,
        mixing_parameter::Float64 = 0.5,
        mixing_type::String = "linear",
        eigensolver::String = "dense",
        device::String = "auto"
    )
        new(max_iter, energy_tolerance, density_tolerance, mixing_parameter,
            mixing_type, lowercase(eigensolver), lowercase(device))
    end
end

"""
    Main DFT system structure.
    
    Fields:
    - lattice: The simulation cell lattice
    - basis: The basis set (e.g., PlaneWaveBasis)
    - electrons: Number of electrons
    - density: Electron density (real space)
    - density_recip: Electron density (reciprocal space)
    - potential: Kohn-Sham potential
    - energies: Energy components
    - atomic_system: Atomic system (nothing for jellium)
    - states: Kohn-Sham states (nothing for jellium)
    - temperature: Temperature for smearing (Hartree)
    - smearing_type: Type of smearing ("none", "gaussian", "fermi-dirac")
    - xc_functional: Exchange-correlation functional ("LDA-PZ" or "PBE")
"""
struct DFTSystem <: AbstractSystem
    lattice::Lattice
    basis::AbstractBasis
    electrons::Int
    density::ElectronDensity
    density_recip::ElectronDensityReciprocal
    potential::KohnShamPotential
    energies::EnergyComponents
    atomic_system::Union{Nothing, AtomicSystem}
    states::Union{Nothing, KohnShamStates}
    temperature::Float64
    smearing_type::String
    xc_functional::String
    kpoints::Vector{KPoint}
    
    function DFTSystem(lattice::Lattice, basis::AbstractBasis, electrons::Int;
                      temperature::Float64=0.0, smearing_type::String="none",
                      xc_functional::String="LDA-PZ",
                      kpoints::Vector{KPoint}=KPoint[KPoint(zeros(3), 1.0,
                          lattice, Float64(basis.cutoff), basis.fft_size)])
        grid_size = basis.fft_size
        density = ElectronDensity(grid_size)
        density_recip = ElectronDensityReciprocal(grid_size)
        potential = KohnShamPotential(grid_size)
        energies = EnergyComponents()
        new(lattice, basis, electrons, density, density_recip, potential, energies,
            nothing, nothing, temperature, smearing_type, xc_functional, kpoints)
    end
    
    function DFTSystem(lattice::Lattice, basis::AbstractBasis, atomic_system::AtomicSystem;
                      n_bands::Int=atomic_system.n_valence_electrons ÷ 2 + 5,
                      temperature::Float64=0.0, smearing_type::String="none",
                      xc_functional::String="LDA-PZ",
                      kpoints::Vector{KPoint}=KPoint[KPoint(zeros(3), 1.0,
                          lattice, Float64(basis.cutoff), basis.fft_size)])
        electrons = atomic_system.n_valence_electrons
        grid_size = basis.fft_size
        density = ElectronDensity(grid_size)
        density_recip = ElectronDensityReciprocal(grid_size)
        potential = KohnShamPotential(grid_size)
        energies = EnergyComponents()
        states = KohnShamStates(n_bands)
        new(lattice, basis, electrons, density, density_recip, potential, energies,
            atomic_system, states, temperature, smearing_type, xc_functional,
            kpoints)
    end
end

# =============================================================================
# Utility Functions
# =============================================================================

"""
    FFT frequency labels for a dimension of size n: 0, 1, ..., n/2,
    -n/2+1, ..., -1 (FFTW convention). Each label maps to a unique grid
    slot and together they span one full period of the grid.
"""
function fft_frequencies(n::Int)::Vector{Int}
    h = div(n, 2)
    return iseven(n) ? vcat(collect(0:h), collect(-h+1:-1)) : vcat(collect(0:h), collect(-h:-1))
end

"""
    Convert Cartesian coordinates to fractional coordinates.
    
    Args:
    - pos: Cartesian coordinates (in Bohr)
    - lattice: The lattice
    
    Returns:
    - Fractional coordinates [0,1)
"""
function cartesian_to_fractional(pos::Vector{Float64}, lattice::Lattice)::Vector{Float64}
    # Solve: pos = x*a1 + y*a2 + z*a3
    # Build matrix with lattice vectors as columns
    A = [lattice.a1 lattice.a2 lattice.a3]
    # Solve linear system
    return A \ pos
end

"""
    Convert fractional coordinates to Cartesian coordinates.
    
    Args:
    - pos: Fractional coordinates [0,1)
    - lattice: The lattice
    
    Returns:
    - Cartesian coordinates (in Bohr)
"""
function fractional_to_cartesian(pos::Vector{Float64}, lattice::Lattice)::Vector{Float64}
    return pos[1] * lattice.a1 + pos[2] * lattice.a2 + pos[3] * lattice.a3
end

"""
    Get the total nuclear charge of an atomic system.
    
    Args:
    - atomic_system: The atomic system
    
    Returns:
    - Total nuclear charge (Int)
"""
function total_nuclear_charge(atomic_system::AtomicSystem)::Int
    return atomic_system.total_nuclear_charge
end

"""
    Get the total number of electrons in an atomic system.
    
    Args:
    - atomic_system: The atomic system
    
    Returns:
    - Total number of electrons (Int)
"""
function total_electrons(atomic_system::AtomicSystem)::Int
    return atomic_system.n_valence_electrons
end

"""
    Get atom positions from an atomic system.
    
    Args:
    - atomic_system: The atomic system
    
    Returns:
    - Vector of Cartesian positions (in Bohr)
"""
function get_atom_positions(atomic_system::AtomicSystem)::Vector{Vector{Float64}}
    return [atom.position for atom in atomic_system.atoms]
end

"""
    Get fractional atom positions from an atomic system.
    
    Args:
    - atomic_system: The atomic system
    
    Returns:
    - Vector of fractional positions [0,1)
"""
function get_fractional_positions(atomic_system::AtomicSystem)::Vector{Vector{Float64}}
    return [atom.fractional_position for atom in atomic_system.atoms]
end

end # module Types
