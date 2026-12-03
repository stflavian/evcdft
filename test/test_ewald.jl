"""
Tests for the Ewald ion-ion energy (Potential/ewald.jl).

Covers:
- erfc implementation against known values (series and continued-fraction
  branches)
- NaCl Madelung energy against the textbook Madelung constant
- eta (splitting parameter) independence for Si and GaAs lattices
- Reference values for Si GTH-LDA against the DFTK test suite numbers
- psp_energy_correction and ion_ion_energy bookkeeping
- SCF integration (total energy includes the ion-ion term)
"""

using Test
using LinearAlgebra

using EVC_DFT
using EVC_DFT.Types
using EVC_DFT.Ewald
using EVC_DFT.Pseudopotentials

@testset "Ewald Ion-Ion Energy" begin
    @testset "erfc" begin
        @test Ewald._erfc(0.0) == 1.0
        @test Ewald._erfc(1.0) ≈ 0.15729920705028513 rtol = 1e-13
        @test Ewald._erfc(2.0) ≈ 0.004677734981047266 rtol = 1e-12
        @test Ewald._erfc(3.0) ≈ 2.2090496998585443e-5 rtol = 1e-10
        @test Ewald._erfc(6.0) ≈ 2.1519736747010594e-17 rtol = 1e-6
        @test Ewald._erfc(-1.0) ≈ 1.8427007929497148 rtol = 1e-13
    end

    @testset "NaCl Madelung Energy" begin
        a = 10.0
        lat = SimpleCubic(a)
        frac = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
                (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5)]
        charges = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]
        positions = [collect([f[1] * a, f[2] * a, f[3] * a]) for f in frac]
        e = ewald_energy(lat, charges, positions)
        reference = 4 * (-1.7475645946331822) / (a / 2)
        @test e ≈ reference rtol = 1e-7
        for η in (0.3, 0.5, 0.7)
            @test ewald_energy(lat, charges, positions; eta=η) ≈ e atol = 1e-10
        end
    end

    @testset "Silicon Reference (vs DFTK)" begin
        a = 10.2631
        lat = Lattice(collect([0.0, a/2, a/2]), collect([a/2, 0.0, a/2]),
                      collect([a/2, a/2, 0.0]))
        positions = [collect([0.0, 0.0, 0.0]), collect([a/4, a/4, a/4])]
        charges = [4.0, 4.0]
        e = ewald_energy(lat, charges, positions)
        # DFTK tutorial value -8.3979253 for their silicon lattice (270.26
        # Bohr^3); the residual difference is the lattice constant.
        @test e ≈ -8.3979253 atol = 1e-5
        for η in (0.5, 1.0, 2.0) .* default_ewald_eta(lat)
            @test ewald_energy(lat, charges, positions; eta=η) ≈ e atol = 1e-10
        end

        basis = PlaneWaveBasis(lat, 5.0, (8, 8, 8))
        coords = zeros(Float64, 2, 4)
        coords[1, 1] = 1
        coords[2, 1] = 1
        coords[2, 2:4] .= a / 4
        system = DFTSystem(lat, basis, AtomicSystem(lat, ["Si"], coords))
        # DFTK "PspCorrection" for Si2 GTH-LDA
        @test psp_energy_correction(system) ≈ -0.2946254 atol = 1e-6
        @test ion_ion_energy(system) ≈ e + psp_energy_correction(system) atol = 1e-12
    end

    @testset "GaAs and Jellium" begin
        a = 10.683
        lat = Lattice(collect([0.0, a/2, a/2]), collect([a/2, 0.0, a/2]),
                      collect([a/2, a/2, 0.0]))
        basis = PlaneWaveBasis(lat, 5.0, (8, 8, 8))
        coords = zeros(Float64, 2, 4)
        coords[1, 1] = 1
        coords[2, 1] = 2
        coords[2, 2:4] .= a * sqrt(3) / 4
        system = DFTSystem(lat, basis, AtomicSystem(lat, ["Ga", "As"], coords))
        e_ref = ion_ion_energy(system)
        # charges 13 and 5: strongly negative, and eta-independent
        @test e_ref < -40.0
        positions = [collect([0.0, 0.0, 0.0]),
                     collect([a * sqrt(3) / 4, a * sqrt(3) / 4, a * sqrt(3) / 4])]
        e_ewald = ewald_energy(lat, [13.0, 5.0], positions)
        for η in (0.2, 0.5, 0.8)
            @test ewald_energy(lat, [13.0, 5.0], positions; eta=η) ≈ e_ewald atol = 1e-10
        end
        @test e_ref ≈ e_ewald + psp_energy_correction(system) atol = 1e-12

        jellium = DFTSystem(SimpleCubic(6.0), PlaneWaveBasis(SimpleCubic(6.0), 10.0,
                                                            (8, 8, 8)), 2)
        @test ion_ion_energy(jellium) == 0.0
        @test psp_energy_correction(jellium) == 0.0
    end

    @testset "SCF Integration" begin
        lattice = SimpleCubic(8.0)
        basis = PlaneWaveBasis(lattice, 10.0, (16, 16, 16))
        coords = zeros(Float64, 1, 4)
        coords[1, 1] = 1.0
        coords[1, 2:4] .= 4.0
        system = DFTSystem(lattice, basis,
                           AtomicSystem(lattice, ["H"], coords))
        params = SCFParameters(max_iter=20, energy_tolerance=1e-8,
                               density_tolerance=1e-8, mixing_parameter=0.3)
        result = self_consistent_field(system, params)
        expected_ion_ion = ion_ion_energy(system)
        @test result.energies.ion_ion ≈ expected_ion_ion atol = 1e-12
        # A single ion with a compensating background: negative and small
        @test expected_ion_ion < 0.0
        @test expected_ion_ion > -1.0
        # The total energy is the sum of its components
        @test result.energies.total ≈ result.energies.kinetic +
                                      result.energies.hartree +
                                      result.energies.exchange +
                                      result.energies.correlation +
                                      result.energies.external +
                                      result.energies.ion_ion atol = 1e-12
        # The hydrogen atom total energy with the Ewald term included.
        # Note that for an isolated system in a finite box the standard
        # plane-wave background convention adds a negative, cell-size
        # dependent offset (which vanishes as the box grows), so the total
        # is below the LDA isolated-atom reference of about -0.445 Ha.
        @test result.energies.total > -0.75
        @test result.energies.total < -0.35
    end
end
