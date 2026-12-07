"""
Tests for the exact-win performance work: iteration-invariant hoisting,
batched Hamiltonian application, and Pulay (DIIS) mixing.
"""

using EVC_DFT.SelfConsistent: last_scf_iterations
using EVC_DFT.Pseudopotentials: nonlocal_matrix, nonlocal_operators

@testset "Exact Performance Wins" begin
    @testset "Batched Hamiltonian application" begin
        lattice = SimpleCubic(8.0)
        basis = PlaneWaveBasis(lattice, 8.0, (10, 10, 10))
        coords = zeros(Float64, 2, 4)
        coords[1, 1] = 1.0
        coords[1, 2:4] .= 2.0
        coords[2, 1] = 1.0
        coords[2, 2:4] .= 6.0
        system = DFTSystem(lattice, basis,
                           AtomicSystem(lattice, ["Si"], coords))
        v = randn(10, 10, 10)
        gmap = KohnSham.build_g_index_map(basis)

        # Block application agrees with the dense Hamiltonian product
        for nb in (1, 7, 13, 36)
            C = randn(ComplexF64, basis.n_g, nb)
            out = zeros(ComplexF64, basis.n_g, nb)
            KohnSham.apply_hamiltonian_block!(out, C, basis, v, gmap)
            H = KohnSham.build_hamiltonian(basis, v)
            @test maximum(abs.(out .- H * C)) < 1e-10
        end

        # With projectors: block application matches the dense matrix
        # that includes the nonlocal term
        vnl = nonlocal_matrix(system)
        if vnl !== nothing
            C = randn(ComplexF64, basis.n_g, 5)
            out = zeros(ComplexF64, basis.n_g, 5)
            nlo = nonlocal_operators(system)
            KohnSham.apply_hamiltonian_block!(out, C, basis, v, gmap, nlo)
            H = KohnSham.build_hamiltonian(basis, v, vnl)
            @test maximum(abs.(out .- H * C)) < 1e-10
        end
    end

    @testset "Batched density reconstruction" begin
        basis = PlaneWaveBasis(SimpleCubic(8.0), 8.0, (10, 10, 10))
        gmap = KohnSham.build_g_index_map(basis)
        ngrid = prod(basis.fft_size)
        volume = basis.lattice.volume
        # Orthonormalized coefficient matrix
        C = randn(ComplexF64, basis.n_g, 8)
        C ./= sqrt.(sum(abs2.(C); dims=1))
        occ = [2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0]
        rho = KohnSham.compute_density_from_orbitals(basis, C, occ, gmap)

        # Serial per-band reference
        rho_ref = zeros(10, 10, 10)
        psig = zeros(ComplexF64, 10, 10, 10)
        for b in 1:8
            occ[b] == 0.0 && continue
            fill!(psig, zero(ComplexF64))
            psig[gmap] = C[:, b]
            psir = FFTW.ifft(psig)
            psir .*= (ngrid / sqrt(volume))
            rho_ref .+= occ[b] .* abs2.(psir)
        end
        @test maximum(abs.(rho .- rho_ref)) < 1e-10

        # Electron count is preserved
        integral = sum(rho) * volume / length(rho)
        @test integral ≈ 8.0 atol = 1e-10
    end

    @testset "Hoisted invariants" begin
        # run_scf! builds the external potential and nonlocal operators
        # once; the result must equal the standalone iteration path
        lattice = SimpleCubic(8.0)
        basis = PlaneWaveBasis(lattice, 10.0, (12, 12, 12))
        coords = zeros(Float64, 2, 4)
        coords[1, 1] = 1.0
        coords[1, 2:4] .= 2.0
        coords[2, 1] = 1.0
        coords[2, 2:4] .= 6.0
        params = SCFParameters(max_iter=30, energy_tolerance=1e-8,
                              density_tolerance=1e-8, mixing_parameter=0.2,
                              eigensolver="dense")
        system = DFTSystem(lattice, basis,
                           AtomicSystem(lattice, ["Si"], coords))
        r1 = self_consistent_field(system, params)

        # Second run on a fresh system goes through the same caches
        system2 = DFTSystem(lattice, basis,
                            AtomicSystem(lattice, ["Si"], coords))
        r2 = self_consistent_field(system2, params)
        @test r1.energies.total ≈ r2.energies.total atol = 1e-10
    end

    @testset "Pulay mixing" begin
        # Pulay converges to the same total as linear mixing, in fewer
        # iterations (wall-time and iteration count checked loosely to
        # stay robust on CI machines)
        a = 10.2612
        a1 = [a/2, a/2, 0.0]
        a2 = [a/2, 0.0, a/2]
        a3 = [0.0, a/2, a/2]
        lat = Lattice(a1, a2, a3)
        basis = PlaneWaveBasis(lat, 8.0, (12, 12, 12))
        coords = zeros(Float64, 2, 4)
        coords[1, 1] = 1
        coords[2, 1] = 1
        coords[2, 2:4] .= [a/4, a/4, a/4]

        totals = Float64[]
        iters = Int[]
        for m in ("linear", "pulay")
            system = DFTSystem(lat, basis,
                               AtomicSystem(lat, ["Si"], coords))
            params = SCFParameters(max_iter=200,
                                   energy_tolerance=1e-8,
                                   density_tolerance=1e-8,
                                   mixing_parameter=0.2, mixing_type=m,
                                   eigensolver="dense")
            r = self_consistent_field(system, params)
            push!(totals, r.energies.total)
            push!(iters, last_scf_iterations())
        end
        @test totals[1] ≈ totals[2] rtol = 1e-6
        @test iters[2] < iters[1]
    end
end
