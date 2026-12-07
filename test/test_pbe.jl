"""
Tests for the PBE generalized gradient approximation (Potential/gga_pbe.jl).

Covers:
- Uniform-density limit: PBE reduces to LDA exchange plus PW92 correlation
- Functional-derivative consistency: the potential satisfies
  dE/dlambda = integral V drho for a smooth density perturbation
- Exchange energy of a Gaussian density: FFT grid vs radial quadrature
- Finiteness in the density tail (underflow guards)
- Jellium and H-atom end-to-end PBE calculations
- Functional dispatch through the SCF
"""

using Test
using LinearAlgebra

using EVC_DFT
using EVC_DFT.Types
using EVC_DFT.PBE
using EVC_DFT.XCFunctionals

@testset "PBE Functional" begin
    @testset "Uniform Density Limit" begin
        lat = SimpleCubic(6.0)
        basis = PlaneWaveBasis(lat, 10.0, (8, 8, 8))
        n0 = 0.05
        ρ = ElectronDensity(basis.fft_size, fill(n0, basis.fft_size))
        e, v = compute_pbe_xc(ρ, basis)
        e_ref = n0 * (lda_exchange_energy(n0) +
                      PBE.pw92_correlation_energy(n0)) * lat.volume
        @test e ≈ e_ref rtol = 1e-12
        @test maximum(v) - minimum(v) < 1e-12
        # The uniform potential is the LDA(PW92) potential: check via the
        # energy derivative of the uniform electron gas
        h = 1e-6
        e_plus = (n0 + h) * (lda_exchange_energy(n0 + h) +
                             PBE.pw92_correlation_energy(n0 + h))
        e_minus = (n0 - h) * (lda_exchange_energy(n0 - h) +
                              PBE.pw92_correlation_energy(n0 - h))
        @test v[1] ≈ (e_plus - e_minus) / (2h) rtol = 1e-6
    end

    @testset "Functional Derivative Consistency" begin
        lat = SimpleCubic(8.0)
        basis = PlaneWaveBasis(lat, 10.0, (32, 32, 32))
        N = 32
        hstep = 8.0 / N
        # Gaussian at the corner (wraps periodically)
        ρg = [begin
                 r = [(i-1)*hstep, (j-1)*hstep, (k-1)*hstep]
                 (π*2.0)^(-3/2) * exp(-sum(abs2, r) / 2.0)
             end for i in 1:N, j in 1:N, k in 1:N]
        normc = sum(ρg) * lat.volume / length(ρg)
        ρg ./= normc
        ρd = ElectronDensity(basis.fft_size, ρg)
        E0, V = compute_pbe_xc(ρd, basis)

        δ = 1e-6
        dρ = [sin(2π*(i-1)/N) * sin(2π*(j-1)/N) * sin(2π*(k-1)/N) *
              ρg[i, j, k] * 2 for i in 1:N, j in 1:N, k in 1:N]
        ρp = ElectronDensity(basis.fft_size, ρg .+ δ .* dρ)
        Ep, _ = compute_pbe_xc(ρp, basis)
        dE_num = (Ep - E0) / δ
        dE_fd = sum(V .* dρ) * (lat.volume / length(ρg))
        @test dE_num ≈ dE_fd rtol = 1e-5
    end

    @testset "Exchange Energy: Grid vs Radial Quadrature" begin
        lat = SimpleCubic(8.0)
        basis = PlaneWaveBasis(lat, 10.0, (32, 32, 32))
        N = 32
        hstep = 8.0 / N
        ρg = [begin
                 r = [(i-1)*hstep - 4.0, (j-1)*hstep - 4.0, (k-1)*hstep - 4.0]
                 (π*2.0)^(-3/2) * exp(-sum(abs2, r) / 2.0)
             end for i in 1:N, j in 1:N, k in 1:N]
        normc = sum(ρg) * lat.volume / length(ρg)
        ρg ./= normc

        gx, gy, gz = PBE.grid_gradient(basis, ρg)
        ex_grid = 0.0
        for idx in eachindex(ρg)
            g = sqrt(gx[idx]^2 + gy[idx]^2 + gz[idx]^2)
            ex_grid += PBE.pbe_exchange_density(ρg[idx], g)
        end
        ex_grid *= lat.volume / length(ρg)

        w = 1e-4
        ex_rad = 0.0
        for r in (w/2):w:14.0
            n = (π*2.0)^(-3/2) * exp(-r^2 / 2.0) / normc
            ex_rad += 4π * r^2 * PBE.pbe_exchange_density(n, r * n) * w
        end
        @test ex_grid ≈ ex_rad rtol = 1e-3
        # PBE exchange must be enhanced over LDA for this density
        @test ex_grid < 0.0
    end

    @testset "Tail Robustness" begin
        for n in [1e-60, 1e-40, 1e-30, 1e-20, 1e-16, 1e-8, 1e-4, 0.05, 10.0]
            for g in [0.0, 1e-30, 1e-20, 1e-15, 1e-10, 1e-5, 1e-2, 1.0, 100.0]
                @test isfinite(PBE.pbe_exchange_density(n, g))
                @test isfinite(PBE.pbe_correlation_density(n, g))
            end
        end
        @test PBE.pbe_exchange_density(0.0, 0.0) == 0.0
        @test PBE.pbe_correlation_density(0.0, 1.0) == 0.0
        @test PBE.pbe_correlation_density(-1.0, 0.0) == 0.0
        @test PBE.pw92_correlation_energy(0.0) == 0.0
    end

    @testset "Jellium PBE" begin
        system = create_uniform_electron_gas(6.0, 2, 10.0, (8, 8, 8);
                                             xc_functional="PBE")
        params = SCFParameters(max_iter=30, energy_tolerance=1e-10,
                               density_tolerance=1e-10, mixing_parameter=0.5)
        result = self_consistent_field(system, params)
        # Uniform density: E_xc (stored in the exchange component)
        # matches the PW92-based uniform-gas value
        n0 = 2 / 216.0
        e_ref = n0 * (lda_exchange_energy(n0) +
                      PBE.pw92_correlation_energy(n0)) * 216.0
        @test result.energies.correlation == 0.0
        @test result.energies.exchange ≈ e_ref rtol = 1e-6
        @test result.energies.ion_ion == 0.0
    end

    @testset "H Atom PBE" begin
        lattice = SimpleCubic(8.0)
        basis = PlaneWaveBasis(lattice, 10.0, (16, 16, 16))
        coords = zeros(Float64, 1, 4)
        coords[1, 1] = 1.0
        coords[1, 2:4] .= 4.0
        system = DFTSystem(lattice, basis,
                            AtomicSystem(lattice, ["H"], coords);
                            xc_functional="PBE")
        @test EVC_DFT.SelfConsistent.pp_functional(system) == "PBE"
        params = SCFParameters(max_iter=20, energy_tolerance=1e-8,
                               density_tolerance=1e-8, mixing_parameter=0.3)
        result = self_consistent_field(system, params)
        ε = result.states.eigenvalues
        @test ε[1] < -0.15
        @test ε[1] > -0.35
        ρ = result.density.data
        @test sum(ρ) * (lattice.volume / length(ρ)) ≈ 1.0 atol = 1e-6
        @test ρ[8, 8, 8] / (1 / lattice.volume) > 20
        @test result.energies.ion_ion < 0.0
        @test result.energies.total < -0.35

        # Default stays LDA with PADE pseudopotentials
        system_lda = DFTSystem(lattice, basis,
                               AtomicSystem(lattice, ["H"], coords))
        @test EVC_DFT.SelfConsistent.pp_functional(system_lda) == "PADE"
        @test_throws ErrorException self_consistent_field(
            DFTSystem(lattice, basis,
                      AtomicSystem(lattice, ["H"], coords);
                      xc_functional="B3LYP"), params)
    end
end
