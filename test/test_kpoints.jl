"""
Tests for Brillouin-zone sampling: k-point grids, per-k plane-wave
sets, weighted occupations, and k-point SCF against exact references.
"""

@testset "K-Points" begin
    @testset "Default Gamma sample" begin
        system = create_uniform_electron_gas(10.0, 2, 5.0, (8, 8, 8))
        @test length(system.kpoints) == 1
        @test is_gamma(system.kpoints[1])
        @test KohnSham.is_gamma_only(system)
        g = system.kpoints[1]
        @test g.gmap == KohnSham.build_g_index_map(system.basis)
        @test g.kinetic == system.basis.g2 ./ 2
        @test g.n_g == system.basis.n_g
    end

    @testset "Monkhorst-Pack grids" begin
        basis = PlaneWaveBasis(SimpleCubic(10.0), 10.0, (16, 16, 16))

        kpts = monkhorst_pack((2, 2, 2), basis)
        @test length(kpts) == 8
        @test sum(k.weight for k in kpts) ≈ 1.0
        @test all(k.weight == 0.125 for k in kpts)
        coords = sort(vec([Tuple(round.(k.coordinate; sigdigits=8)) for k in kpts]))
        @test coords == sort(vec([(i / 4, j / 4, m / 4)
                              for i in (-1, 1), j in (-1, 1), m in (-1, 1)]))

        centered = monkhorst_pack((2, 2, 2), basis; centered=true)
        ccoords = sort(vec([Tuple(round.(k.coordinate; sigdigits=8)) for k in centered]))
        @test ccoords == sort(vec([(i / 2, j / 2, m / 2)
                              for i in 0:1, j in 0:1, m in 0:1]))

        one = monkhorst_pack((1, 1, 2), basis)
        @test length(one) == 2
        @test all(iszero, one[1].coordinate[1:2])
        @test one[1].coordinate[3] == -0.25
        @test one[2].coordinate[3] == 0.25

        @test [k.coordinate for k in kpoint_grid((2, 2, 2), basis, "Gamma")] ==
              [k.coordinate for k in monkhorst_pack((2, 2, 2), basis; centered=true)]
        @test [k.coordinate for k in kpoint_grid((2, 2, 2), basis, "MP")] ==
              [k.coordinate for k in kpts]
        @test_throws ErrorException kpoint_grid((2, 2, 2), basis, "bogus")
    end

    @testset "Per-k plane-wave set" begin
        basis = PlaneWaveBasis(SimpleCubic(10.0), 10.0, (16, 16, 16))
        k = KPoint([0.25, 0.0, 0.0], 1.0, basis.lattice, basis.cutoff,
                   basis.fft_size)
        @test k.n_g > 0
        @test length(k.gmap) == k.n_g
        @test length(k.kinetic) == k.n_g
        @test all(k.kinetic .<= basis.cutoff + 1e-12)
        # |G+k|^2/2 for the zero G vector is |k|^2/2
        b1 = basis.lattice.b1
        @test minimum(abs.(k.kinetic .- dot(b1, b1) / 32)) < 1e-12
    end

    @testset "Weighted occupations" begin
        eigs = [[0.0, 1.0], [0.5, 2.0]]
        weights = [0.5, 0.5]
        occ, fermi = KohnSham.compute_occupations_kpoints(eigs, weights, 2, 0.0)
        @test occ[1] == [2.0, 0.0]
        @test occ[2] == [2.0, 0.0]
        @test fermi ≈ 0.5
        @test sum(weights[ik] * sum(occ[ik]) for ik in 1:2) ≈ 2.0

        # Partial filling: 3 electrons in the same sample
        occ, fermi = KohnSham.compute_occupations_kpoints(eigs, weights, 3, 0.0)
        @test occ[1] == [2.0, 2.0]
        @test occ[2] == [2.0, 0.0]
        @test sum(weights[ik] * sum(occ[ik]) for ik in 1:2) ≈ 3.0

        # 4 electrons: all four states filled
        occ, fermi = KohnSham.compute_occupations_kpoints(eigs, weights, 4, 0.0)
        @test sum(weights[ik] * sum(occ[ik]) for ik in 1:2) ≈ 4.0
        @test occ[1][2] == 2.0
        @test occ[2][2] == 2.0

        # Smearing: occupations integrate to the electron count
        occ, fermi = KohnSham.compute_occupations_kpoints(eigs, weights, 3, 0.05)
        n = sum(weights[ik] * sum(occ[ik]) for ik in 1:2)
        @test n ≈ 3.0 atol = 1e-10

        @test_throws ErrorException KohnSham.compute_occupations_kpoints(
            eigs, [1.0], 2, 0.0)
    end

    @testset "Jellium k-grid vs analytic" begin
        # 2 electrons over an 8-point Monkhorst-Pack grid: all lowest
        # bands |k|^2/2 are degenerate, so each k-point carries the same
        # occupation and the kinetic energy is analytic
        a = 10.0
        system = create_uniform_electron_gas(a, 2, 10.0, (12, 12, 12))
        kpts = monkhorst_pack((2, 2, 2), system.basis)
        empty!(system.kpoints); append!(system.kpoints, kpts)
        params = SCFParameters(max_iter=10, energy_tolerance=1e-10,
                              density_tolerance=1e-10)
        r = self_consistent_field(system, params)
        ekin_analytic = 3 * (pi / (2a))^2
        @test r.energies.kinetic ≈ ekin_analytic rtol = 1e-12
        @test r.energies.hartree < 1e-10
        @test sum(r.density.data) * a^3 / length(r.density.data) ≈ 2.0 atol = 1e-10
    end

    @testset "Supercell folding equivalence" begin
        # A Gamma-only 2x2x2 supercell of jellium samples exactly the
        # Gamma-centered 2x2x2 k-grid of the small cell (plane-wave sets
        # correspond by parity), so the total energies must agree to
        # machine precision up to the factor 8 in system size
        L = 8.0
        temperature = 0.02
        lattice = SimpleCubic(L)
        basis_small = PlaneWaveBasis(lattice, 5.0, (10, 10, 10))
        sys_small = DFTSystem(lattice, basis_small, 2; temperature=temperature)
        kpts = monkhorst_pack((2, 2, 2), basis_small; centered=true)
        empty!(sys_small.kpoints); append!(sys_small.kpoints, kpts)
        params = SCFParameters(max_iter=15, energy_tolerance=1e-12,
                              density_tolerance=1e-12)
        r_small = self_consistent_field(sys_small, params)

        lattice_super = SimpleCubic(2L)
        basis_super = PlaneWaveBasis(lattice_super, 5.0, (20, 20, 20))
        sys_super = DFTSystem(lattice_super, basis_super, 16;
                              temperature=temperature)
        r_super = self_consistent_field(sys_super, params)

        @test r_small.energies.total * 8 ≈ r_super.energies.total atol = 1e-8
        @test r_small.energies.kinetic * 8 ≈ r_super.energies.kinetic atol = 1e-8
        @test r_small.energies.exchange * 8 ≈ r_super.energies.exchange atol = 1e-8
    end

    @testset "KPointsGrid input key" begin
        hsd = """
        Geometry = {
            LatticeVectors {
                8.0  0.0  0.0
                0.0  8.0  0.0
                0.0  0.0  8.0
            }
            ElectronGas {
                NumElectrons = 2
            }
        }
        Hamiltonian = DFT { XCFunctional = "LDA-PZ" }
        Options = {
            EnergyCutoff = 10.0
            KPointsGrid = 2
            KPointsMode = Gamma
        }
        """
        system = parse_input_string(hsd)
        @test length(system.kpoints) == 8
        @test sum(k.weight for k in system.kpoints) ≈ 1.0
        coords = sort([Tuple(round.(k.coordinate; sigdigits=8)) for k in system.kpoints])
        @test (0.0, 0.0, 0.0) in coords
        @test (0.5, 0.5, 0.5) in coords

        hsd_mp = replace(hsd, "KPointsMode = Gamma" => "KPointsMode = MP")
        system_mp = parse_input_string(hsd_mp)
        coords_mp = [Tuple(round.(k.coordinate; sigdigits=8))
                     for k in system_mp.kpoints]
        @test !((0.0, 0.0, 0.0) in coords_mp)

        hsd_default = """
        Geometry = {
            LatticeVectors {
                8.0  0.0  0.0
                0.0  8.0  0.0
                0.0  0.0  8.0
            }
            ElectronGas {
                NumElectrons = 2
            }
        }
        Hamiltonian = DFT { XCFunctional = "LDA-PZ" }
        Options = {
            EnergyCutoff = 10.0
        }
        """
        system_default = parse_input_string(hsd_default)
        @test length(system_default.kpoints) == 1
        @test is_gamma(system_default.kpoints[1])
    end
end
