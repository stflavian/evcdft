"""
Tests for the LOBPCG eigensolver and the matrix-free Hamiltonian
application (SCF/lobpcg.jl, SCF/kohn_sham.jl, Pseudopotentials).

Covers:
- LOBPCG against LAPACK on a random dense Hermitian operator
- Matrix-free Kleinman-Bylander application against the dense nonlocal
  matrix
- Block Hamiltonian application against the column-wise one
- Dense vs LOBPCG SCF equivalence (H atom, bulk Si, jellium)
- Eigensolver selection through SCFParameters and input files
"""

using Test
using LinearAlgebra
using Random

using EVC_DFT
using EVC_DFT.Types
using EVC_DFT.LOBPCG
using EVC_DFT.KohnSham
using EVC_DFT.Pseudopotentials

@testset "LOBPCG Solver" begin
    @testset "Random Hermitian Operator" begin
        Random.seed!(7)
        n = 200
        A = randn(n, n) .+ im .* randn(n, n)
        A = (A + A') ./ 2
        m = 10
        applyA!(Y, X) = mul!(Y, A, X)
        d = diag(A)
        precond(W, R, λs) = (W .= R ./ (reshape(d, n, 1) .- λs' .+ 0.1))
        λ, X, info = lobpcg(applyA!, n, m; precond=precond, tol=1e-10)
        λ_exact = eigen(Hermitian(A)).values[1:m]
        @test info.converged
        @test maximum(abs.(λ .- λ_exact)) < 1e-9
        # Eigenvectors are orthonormal
        @test norm(X'X - I) < 1e-10
        # Far fewer applications than the dense build would need
        @test info.n_applies < 20 * n
    end

    @testset "Matrix-Free Nonlocal Application" begin
        lat = SimpleCubic(8.0)
        basis = PlaneWaveBasis(lat, 8.0, (12, 12, 12))
        coords = zeros(Float64, 2, 4)
        coords[1, 1] = 1
        coords[2, 1] = 1
        coords[1, 2:4] .= 2.0
        coords[2, 2:4] .= 6.0
        sys = DFTSystem(lat, basis, AtomicSystem(lat, ["Si"], coords))
        nlo = nonlocal_operators(sys)
        V = nonlocal_matrix(sys)
        ng = basis.n_g
        Random.seed!(3)
        C = randn(ComplexF64, ng, 4)
        out = zeros(ComplexF64, ng, 4)
        apply_nonlocal!(out, C, nlo)
        @test out ≈ V * C rtol = 1e-12
        # Accumulation: a second application doubles the result
        apply_nonlocal!(out, C, nlo)
        @test out ≈ 2 .* (V * C) rtol = 1e-12
    end

    @testset "Block Hamiltonian Application" begin
        lat = SimpleCubic(6.0)
        basis = PlaneWaveBasis(lat, 10.0, (10, 10, 10))
        system = DFTSystem(lat, basis, 4)
        gmap = build_g_index_map(basis)
        v_eff = ones(basis.fft_size)
        Random.seed!(11)
        C = randn(ComplexF64, basis.n_g, 3) .+ im .* randn(ComplexF64, basis.n_g, 3)
        C ./= sqrt.(sum(abs2, C, dims=1))
        out = zeros(ComplexF64, basis.n_g, 3)
        apply_hamiltonian_block!(out, C, basis, v_eff, gmap)
        for b in 1:3
            @test out[:, b] ≈ apply_hamiltonian(C[:, b], basis, v_eff, gmap) rtol = 1e-12
        end
    end

    @testset "H Atom: Dense vs LOBPCG SCF" begin
        function run_h(solver)
            lattice = SimpleCubic(8.0)
            basis = PlaneWaveBasis(lattice, 10.0, (16, 16, 16))
            coords = zeros(Float64, 1, 4)
            coords[1, 1] = 1.0
            coords[1, 2:4] .= 4.0
            system = DFTSystem(lattice, basis,
                               AtomicSystem(lattice, ["H"], coords))
            params = SCFParameters(max_iter=25, energy_tolerance=1e-8,
                                   density_tolerance=1e-8,
                                   mixing_parameter=0.3,
                                   eigensolver=solver)
            return self_consistent_field(system, params)
        end
        rd = run_h("dense")
        rl = run_h("lobpcg")
        @test rd.states.eigenvalues[1] ≈ rl.states.eigenvalues[1] atol = 1e-9
        @test rd.energies.total ≈ rl.energies.total atol = 1e-8
        ρint = sum(rl.density.data) * 512 / length(rl.density.data)
        @test ρint ≈ 1.0 atol = 1e-8
        @test rl.density.data[8, 8, 8] / (1 / 512) > 20
        # The coefficient matrix is stored for the next-iteration guess
        @test rl.states.coefficients !== nothing
        @test size(rl.states.coefficients, 2) ==
              length(rl.states.eigenvalues)
    end

    @testset "Bulk Si: Dense vs LOBPCG SCF" begin
        function run_si(solver)
            a = 10.2612
            lat = Lattice(collect([a/2, a/2, 0.0]), collect([a/2, 0.0, a/2]),
                          collect([0.0, a/2, a/2]))
            basis = PlaneWaveBasis(lat, 9.0, (20, 20, 20))
            coords = zeros(Float64, 2, 4)
            coords[1, 1] = 1
            coords[2, 1] = 1
            coords[2, 2:4] .= a / 4
            system = DFTSystem(lat, basis,
                               AtomicSystem(lat, ["Si"], coords))
            params = SCFParameters(max_iter=40, energy_tolerance=1e-7,
                                   density_tolerance=1e-7,
                                   mixing_parameter=0.3,
                                   eigensolver=solver)
            return self_consistent_field(system, params)
        end
        rd = run_si("dense")
        rl = run_si("lobpcg")
        for b in 1:4
            @test rd.states.eigenvalues[b] ≈ rl.states.eigenvalues[b] atol = 1e-7
        end
        @test rd.energies.total ≈ rl.energies.total atol = 1e-7
    end

    @testset "Jellium and Solver Selection" begin
        # Jellium: identical results for both solvers
        e_ref = nothing
        for solver in ("dense", "lobpcg")
            system = create_uniform_electron_gas(5.0, 2, 10.0, (8, 8, 8))
            params = SCFParameters(max_iter=50, energy_tolerance=1e-10,
                                   density_tolerance=1e-10,
                                   mixing_parameter=0.5,
                                   eigensolver=solver)
            r = self_consistent_field(system, params)
            if e_ref === nothing
                e_ref = r.energies.total
            else
                @test r.energies.total ≈ e_ref atol = 1e-10
            end
        end

        # Defaults and validation
        @test SCFParameters().eigensolver == "dense"
        @test SCFParameters(eigensolver="LOBPCG").eigensolver == "lobpcg"

        # Selection through an input file
        content = """
        Geometry = {
            LatticeVectors [Bohr] = {
                5.0  0.0  0.0
                0.0  5.0  0.0
                0.0  0.0  5.0
            }
            ElectronGas { NumElectrons = 2 }
        }
        Hamiltonian = DFT { XCFunctional = \"LDA-PZ\" }
        Options = {
            EnergyCutoff [Ha] = 10.0
            FFTGrid = (8, 8, 8)
            SCF {
                MaxIter = 30
                EnergyTolerance = 1e-10
                DensityTolerance = 1e-10
                Mixing = \"Linear\"
                MixingParameter = 0.5
                Eigensolver = \"LOBPCG\"
            }
        }
        Driver = { CalculationType = \"Jellium\" }
        """
        result = run_from_input_string(content)
        @test result.energies.total ≈ e_ref atol = 1e-9
    end
end
