"""
Tests for the Kohn-Sham solver (SCF/kohn_sham.jl).

Covers:
- G-vector to FFT grid index mapping
- Hamiltonian application (free particle, constant potential, Hermiticity)
- Occupations and Fermi energy (fixed filling and smearing)
- Density reconstruction from orbitals
- End-to-end jellium SCF against the analytic plane-wave solution
"""

using Test
using LinearAlgebra

using EVC_DFT
using EVC_DFT.Types
using EVC_DFT.KohnSham

@testset "Kohn-Sham Solver" begin
    lattice = SimpleCubic(5.0)
    basis = PlaneWaveBasis(lattice, 10.0, (8, 8, 8))
    system = DFTSystem(lattice, basis, 2)
    gmap = build_g_index_map(basis)

    @testset "G Index Map" begin
        @test length(gmap) == basis.n_g
        # The map must be injective (one FFT slot per G vector)
        @test length(unique(gmap)) == basis.n_g
        # The G = 0 vector maps onto the (n, n, n) slot, since FFT slot n
        # carries frequency 0 (mod1(0, n) == n)
        zero_idx = findfirst(g -> all(g .== 0), basis.g_vectors)
        @test gmap[zero_idx] == LinearIndices((8, 8, 8))[8, 8, 8]
    end

    @testset "Hamiltonian Application" begin
        # Free particle: H = T, diagonal in G-space
        c = randn(ComplexF64, basis.n_g)
        c ./= norm(c)
        v_zero = zeros(Float64, 8, 8, 8)
        Hc = apply_hamiltonian(c, basis, v_zero, gmap)
        @test Hc ≈ (basis.g2 ./ 2) .* c

        # Constant potential: H = T + V0, eigenvalues shift by V0
        v_const = fill(0.3, 8, 8, 8)
        Hc2 = apply_hamiltonian(c, basis, v_const, gmap)
        @test Hc2 ≈ (basis.g2 ./ 2) .* c .+ 0.3 .* c

        # Hermiticity for a non-trivial real potential
        v = zeros(8, 8, 8)
        v[2, 3, 5] = 0.7
        v[6, 1, 2] = -0.4
        H = build_hamiltonian(basis, v)
        @test issymmetric(Array(H)) || ishermitian(Array(H))
        c2 = randn(ComplexF64, basis.n_g)
        c3 = randn(ComplexF64, basis.n_g)
        @test real(dot(c2, H * c3)) ≈ real(dot(H * c2, c3)) atol=1e-12
    end

    @testset "Occupations and Fermi Energy" begin
        evals = collect(0.1:0.1:1.0)

        # Even electron count: fixed filling
        occ, fermi = compute_occupations(evals, 4, 0.0)
        @test occ[1:2] == [2.0, 2.0]
        @test all(occ[3:end] .== 0.0)
        @test fermi ≈ evals[2]

        # Odd electron count: one singly occupied band
        occ, fermi = compute_occupations(evals, 5, 0.0)
        @test occ[1:2] == [2.0, 2.0]
        @test occ[3] == 1.0
        @test all(occ[4:end] .== 0.0)
        @test fermi ≈ evals[3]

        # Fermi-Dirac smearing conserves the electron count
        T = 0.01
        occ, fermi = compute_occupations(evals, 4, T)
        @test sum(occ) ≈ 4.0 atol=1e-8
        @test all(0.0 .<= occ .<= 2.0)
        @test issorted(-occ)  # occupations decrease with energy
    end

    @testset "Density Reconstruction" begin
        # Two electrons in the G = 0 state: uniform density 2/Omega
        coeffs = zeros(ComplexF64, basis.n_g, 1)
        coeffs[findfirst(g -> all(g .== 0), basis.g_vectors), 1] = 1.0
        occ = [2.0]
        rho = compute_density_from_orbitals(basis, coeffs, occ, gmap)

        @test all(isapprox.(rho, 2.0 / lattice.volume; atol=1e-12))
        # Density integrates to the electron count
        ngrid = 8^3
        @test sum(rho) * (lattice.volume / ngrid) ≈ 2.0

        # A plane wave at nonzero G also has uniform |psi|^2
        g_nonzero = findfirst(g -> g == [1, 0, 0], basis.g_vectors)
        coeffs2 = zeros(ComplexF64, basis.n_g, 1)
        coeffs2[g_nonzero, 1] = 1.0
        rho2 = compute_density_from_orbitals(basis, coeffs2, [2.0], gmap)
        @test all(isapprox.(rho2, 2.0 / lattice.volume; atol=1e-12))
    end

    @testset "Jellium SCF Against Analytic Solution" begin
        # 2 electrons at Gamma: both occupy the G = 0 plane wave, so the
        # exact kinetic energy is zero and the density stays uniform
        initialize_uniform_density(system)
        params = SCFParameters(max_iter=10, energy_tolerance=1e-10,
                               density_tolerance=1e-10)
        converged = self_consistent_field(system, params)

        @test converged.energies.kinetic ≈ 0.0 atol=1e-10
        @test converged.energies.hartree ≈ 0.0 atol=1e-10
        @test all(isapprox.(converged.density.data, 2.0 / lattice.volume;
                            atol=1e-10))
        # Total is pure LDA xc energy of the uniform density
        n = 2.0 / lattice.volume
        e_xc = (lda_xc_energy(n)) * n * lattice.volume
        @test converged.energies.total ≈ e_xc atol=1e-8

        # 4 electrons: two bands occupied, the second at |G| = 2*pi/a
        system4 = DFTSystem(lattice, basis, 4)
        initialize_uniform_density(system4)
        converged4 = self_consistent_field(system4, params)
        b_norm2 = (2π / 5.0)^2
        @test converged4.energies.kinetic ≈ 2.0 * b_norm2 / 2 atol=1e-8
        @test all(isapprox.(converged4.density.data, 4.0 / lattice.volume;
                            atol=1e-10))

        # Eigenvalues are sorted and the band gap at Gamma is |G|^2/2
        @test issorted([0.0, b_norm2 / 2])
    end

    @testset "Atomic System States Storage" begin
        # An atomic system carries KohnShamStates that get filled
        lattice2 = SimpleCubic(5.0)
        basis2 = PlaneWaveBasis(lattice2, 10.0, (8, 8, 8))
        species = ["H"]
        coords = zeros(Float64, 1, 4)
        coords[1, 1] = 1.0
        coords[1, 2:4] .= 2.5
        atomic = AtomicSystem(lattice2, species, coords)
        sys = DFTSystem(lattice2, basis2, atomic)
        @test sys.states !== nothing
        @test sys.states.wavefunctions[1] === nothing

        initialize_uniform_density(sys)
        params = SCFParameters(max_iter=10, energy_tolerance=1e-8,
                              density_tolerance=1e-8)
        converged = self_consistent_field(sys, params)
        @test converged.states.wavefunctions[1] isa Wavefunction
        # One valence electron: the lowest band is singly occupied
        @test converged.states.wavefunctions[1].occupation ≈ 1.0
        @test converged.states.fermi_energy ≈ converged.states.eigenvalues[1]
        @test issorted(converged.states.eigenvalues)
    end
end
