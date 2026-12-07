"""
Tests for the GTH/HGH pseudopotentials (Potential/pseudopotentials.jl).

Covers:
- Parsing of the bundled GTH parameter database
- Local part Fourier transform (G = 0 convention, Gaussian damping)
- Cartesian harmonics addition theorem
- Analytic projector Fourier transforms against direct 3D numerical
  integration of the real-space HGH radial functions
- Hartree potential normalization for a non-uniform (Gaussian) density
- Nonlocal matrix Hermiticity and valence electron counting
- Qualitative H-atom SCF (bound state, normalized localized density)
"""

using Test
using LinearAlgebra
using FFTW

using EVC_DFT
using EVC_DFT.Types
using EVC_DFT.PlaneWave
using EVC_DFT.Pseudopotentials
using EVC_DFT.Constants: π

@testset "Pseudopotentials" begin
    @testset "Database Parsing" begin
        h = load_gth("H")
        @test h.z_val == 1
        @test h.rloc ≈ 0.2
        @test length(h.cexp) == 2
        @test isempty(h.channels)

        si = load_gth("Si")
        @test si.z_val == 4
        @test si.rloc ≈ 0.44
        @test length(si.cexp) == 1
        @test length(si.channels) == 2
        @test [first(c) for c in si.channels] == [0, 1]
        l0, r0, h0 = si.channels[1]
        @test size(h0) == (2, 2)
        @test h0 == h0'
        l1, r1, h1 = si.channels[2]
        @test size(h1) == (1, 1)

        ga = load_gth("Ga")
        @test ga.z_val == 13
        @test length(ga.channels) == 3
        @test [first(c) for c in ga.channels] == [0, 1, 2]

        si_pbe = load_gth("Si", "PBE")
        @test si_pbe.z_val == 4
        @test si_pbe !== si
        @test load_gth("H", "PBE").rloc ≈ 0.2

        @test_throws ErrorException load_gth("Xx")
        @test_throws ErrorException load_gth("Fr", "PBE")
        @test_throws ErrorException load_gth("Ra", "PADE")

        # Extended database: representative 3d, 5d, 4f and 5f elements
        fe = load_gth("Fe")
        @test fe.z_val == 16
        @test length(fe.channels) == 3
        w = load_gth("W")
        @test w.z_val == 14
        @test [first(c) for c in w.channels] == [0, 1, 2]
        ce = load_gth("Ce", "PBE")
        @test ce.z_val == 12
        @test [first(c) for c in ce.channels] == [0, 1, 2, 3]
        @test size(ce.channels[end][3]) == (1, 1)
        u = load_gth("U", "PBE")
        @test u.z_val == 14
        @test [first(c) for c in u.channels] == [0, 1, 2, 3]
    end

    @testset "Local Part Fourier Transform" begin
        h = load_gth("H")
        Ω = 100.0
        @test gth_vloc_G(h, 0.0, Ω) == 0.0
        v1 = gth_vloc_G(h, 1.0, Ω)
        @test v1 < 0
        @test abs(v1) > abs(gth_vloc_G(h, 16.0, Ω))
        @test abs(gth_vloc_G(h, 3600.0, Ω)) < 1e-8
        for Ω2 in (50.0, 200.0)
            @test gth_vloc_G(h, 1.0, Ω2) ≈ v1 * Ω / Ω2
        end
    end

    @testset "Cartesian Harmonics Addition Theorem" begin
        dirs = [(0.3, -0.7, 0.2), (-1.0, 0.4, 0.9), (0.1, 0.2, 3.0)]
        for l in 0:3
            for (g1, g2) in ((dirs[1], dirs[2]), (dirs[1], dirs[3]))
                n1 = sqrt(sum(abs2, g1))
                n2 = sqrt(sum(abs2, g2))
                A1 = Pseudopotentials.cartesian_harmonics(l, g1...)
                A2 = Pseudopotentials.cartesian_harmonics(l, g2...)
                cosθ = dot(collect(g1), collect(g2)) / (n1 * n2)
                legendre = l == 0 ? 1.0 :
                           l == 1 ? cosθ :
                           l == 2 ? (3cosθ^2 - 1) / 2 :
                           (5cosθ^3 - 3cosθ) / 2
                @test dot(A1, A2) ≈ (2l + 1) / (4π) * legendre atol = 1e-12
            end
        end
        @test Pseudopotentials.cartesian_harmonics(1, 0.0, 0.0, 0.0) == zeros(3)
        @test Pseudopotentials.cartesian_harmonics(2, 0.0, 0.0, 0.0) == zeros(5)
        @test length(Pseudopotentials.cartesian_harmonics(3, 0.1, 0.2, 0.3)) == 7
        @test Pseudopotentials.cartesian_harmonics(3, 0.0, 0.0, 0.0) == zeros(7)
    end

    @testset "Projector Fourier Transform (analytic vs numeric)" begin
        gamma_halfint(k::Int) =
            k == 1 ? sqrt(π) :
            sqrt(π) * prod(1:2:k-2) / 2^((k - 1) ÷ 2)
        p_real(l, i, r, r_l) = begin
            kk = 2l + 4i - 1
            sqrt(2) * r^(l + 2(i - 1)) * exp(-r^2 / (2r_l^2)) /
                (r_l^(kk / 2) * sqrt(gamma_halfint(kk)))
        end
        numeric_projector(l, i, r_l, α, G; volume, n=80) = begin
            L = 8r_l
            step = 2L / n
            total = 0.0im
            for a in 0:n, b in 0:n, c in 0:n
                wa = (a == 0 || a == n) ? 1 : (iseven(a) ? 2 : 4)
                wb = (b == 0 || b == n) ? 1 : (iseven(b) ? 2 : 4)
                wc = (c == 0 || c == n) ? 1 : (iseven(c) ? 2 : 4)
                r = (a * step - L, b * step - L, c * step - L)
                rn = sqrt(r[1]^2 + r[2]^2 + r[3]^2)
                total += wa * wb * wc * p_real(l, i, rn, r_l) *
                         Pseudopotentials.cartesian_harmonics(l, r...)[α] *
                         exp(-1im * dot(collect(G), collect(r)))
            end
            total * (step / 3)^3 / sqrt(volume)
        end

        r_l = 0.42273813
        volume = 250.0
        for (l, i, α, G) in [(0, 1, 1, (1.0, 0.5, 0.2)),
                             (0, 3, 1, (0.3, 1.1, 0.7)),
                             (1, 1, 1, (1.0, 0.5, 0.2)),
                             (1, 2, 2, (0.8, 0.6, 1.5)),
                             (2, 1, 1, (0.9, 0.4, 1.3)),
                             (2, 1, 4, (0.9, 0.4, 1.3)),
                             (3, 1, 1, (1.0, 0.5, 0.2)),
                             (3, 1, 4, (0.8, 0.6, 1.5)),
                             (3, 1, 7, (0.9, 0.4, 1.3))]
            g = sqrt(sum(abs2, G))
            analytic = (-1im)^l * Pseudopotentials.projector_radial_G(l, i, g, r_l, volume) *
                       Pseudopotentials.cartesian_harmonics(l, G...)[α]
            numeric = numeric_projector(l, i, r_l, α, G; volume=volume)
            @test analytic ≈ numeric rtol = 1e-5
        end
    end

    @testset "Reference Values (Si GTH-LDA, vs DFTK test suite)" begin
        si = load_gth("Si")
        for (g2, ref) in [(0.01, -400.395448865164),
                          (0.05, -80.39317320182417),
                          (0.14, -28.95951714682582),
                          (14.0, -0.275673388844235),
                          (100.0, -5.1468909215285576e-5)]
            @test gth_vloc_G(si, g2, 1.0) ≈ ref * 4π rtol = 1e-12
        end
        r0 = si.channels[1][2]
        r1 = si.channels[2][2]
        for (g2, refs) in [(0.01, (6.497277328372439, 10.059542796942894)),
                           (0.1, (6.445236803354619, 9.925438587886482)),
                           (1.0, (5.947214691896995, 8.664551612201326)),
                           (10.0, (2.661098803299718, 1.666783598475508))]
            g = sqrt(g2)
            @test Pseudopotentials.projector_radial_G(0, 1, g, r0, 1.0) ≈ refs[1] rtol = 1e-12
            @test Pseudopotentials.projector_radial_G(0, 2, g, r0, 1.0) ≈ refs[2] rtol = 1e-12
        end
        for (g2, ref) in [(0.01, 12.666281142268161),
                         (0.1, 12.430208137727789),
                         (1.0, 10.249557409656868)]
            g = sqrt(g2)
            @test Pseudopotentials.projector_radial_G(0, 3, g, r0, 1.0) ≈ ref rtol = 1e-12
        end
        for (g2, refs) in [(0.01, (0.3149163627204332, 0.5320561298294422)),
                           (0.1, (0.9853983576555614, 1.657814585041487)),
                           (0.3, (1.667197861646941, 2.778424038171201)),
                           (1.0, (2.8039993470553535, 4.517311337690638)),
                           (10.0, (3.0863036233824626, 2.7698566262467117))]
            g = sqrt(g2)
            @test Pseudopotentials.projector_radial_G(1, 1, g, r1, 1.0) ≈ refs[1] rtol = 1e-12
            # The i = 2 reference agrees to ~1e-9 (rounding in the upstream
            # reference), so use a slightly looser tolerance there.
            @test Pseudopotentials.projector_radial_G(1, 2, g, r1, 1.0) ≈ refs[2] rtol = 1e-8
        end
        for (g2, ref) in [(0.01, 0.7482799478933317),
                         (0.1, 2.321676914155303),
                         (1.0, 6.053770711942623)]
            g = sqrt(g2)
            @test Pseudopotentials.projector_radial_G(1, 3, g, r1, 1.0) ≈ ref rtol = 1e-12
        end
    end

    @testset "Hartree Potential Normalization" begin
        lattice = SimpleCubic(6.0)
        basis = PlaneWaveBasis(lattice, 10.0, (16, 16, 16))
        ρ = zeros(basis.fft_size)
        L = lattice.a1[1]
        for i in 1:16, j in 1:16, k in 1:16
            r = ((i - 1) * L / 16, (j - 1) * L / 16, (k - 1) * L / 16)
            ρ[i, j, k] = exp(-sum(abs2, collect(r)) / 2)
        end
        ρ ./= sum(ρ) * lattice.volume / length(ρ)
        v_h = compute_hartree_potential(ElectronDensity(basis.fft_size, ρ), basis)

        ρ_g = fft_forward(ρ)
        v_g = FFTW.fft(v_h)
        nx, ny, nz = basis.fft_size
        b1, b2, b3 = lattice.b1, lattice.b2, lattice.b3
        checked = 0
        for i in 3:5, j in 3:5, k in 3:5
            gi = i - 1
            gj = j - 1
            gk = k - 1
            gcart = gi * b1 + gj * b2 + gk * b3
            g2 = dot(gcart, gcart)
            lhs = v_g[i, j, k] * g2 / (4π * ρ_g[i, j, k])
            @test lhs ≈ 1.0 rtol = 1e-10
            checked += 1
        end
        @test checked > 0
    end

    @testset "External Potential and Nonlocal Matrix" begin
        lattice = SimpleCubic(8.0)
        basis = PlaneWaveBasis(lattice, 10.0, (12, 12, 12))
        coords = zeros(Float64, 1, 4)
        coords[1, 1] = 1.0
        coords[1, 2:4] .= 4.0
        h_system = DFTSystem(lattice, basis,
                             AtomicSystem(lattice, ["H"], coords))
        @test build_external_potential!(h_system) === h_system.potential.external
        vext = h_system.potential.external
        @test vext[7, 7, 7] < -0.3
        @test vext[2, 2, 2] > vext[7, 7, 7]
        @test abs(sum(vext)) < 1e-8 * length(vext) * abs(minimum(vext)) + 1e-10
        @test nonlocal_matrix(h_system) === nothing
        @test valence_electron_count(h_system) == 1

        si_coords = zeros(Float64, 2, 4)
        si_coords[1, 1] = 1.0
        si_coords[2, 1] = 1.0
        si_coords[1, 2:4] .= 2.0
        si_coords[2, 2:4] .= 6.0
        si_system = DFTSystem(lattice, basis,
                              AtomicSystem(lattice, ["Si"], si_coords))
        vnl = nonlocal_matrix(si_system)
        @test vnl !== nothing
        @test vnl == vnl'
        @test valence_electron_count(si_system) == 8

        gaas_coords = zeros(Float64, 2, 4)
        gaas_coords[1, 1] = 1
        gaas_coords[2, 1] = 2
        gaas_coords[1, 2:4] .= 3.0
        gaas_coords[2, 2:4] .= 5.0
        gaas = DFTSystem(lattice, basis,
                         AtomicSystem(lattice, ["Ga", "As"], gaas_coords))
        @test valence_electron_count(gaas) == 13 + 5
        @test nonlocal_matrix(gaas) !== nothing

        # A 4f element exercises the l = 3 projectors in the KB matrix
        ce_coords = zeros(Float64, 1, 4)
        ce_coords[1, 1] = 1.0
        ce_coords[1, 2:4] .= 4.0
        ce = DFTSystem(lattice, basis,
                       AtomicSystem(lattice, ["Ce"], ce_coords))
        vnl_ce = nonlocal_matrix(ce; functional="PBE")
        @test vnl_ce !== nothing
        @test vnl_ce == vnl_ce'
        @test valence_electron_count(ce; functional="PBE") == 12
    end

    @testset "H Atom SCF" begin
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
        ε = result.states.eigenvalues
        # Validated against DFTK (GTH-LDA H, T = 0.01 smearing):
        # eps1 = -0.2481 (EVC) vs -0.2479 (DFTK)
        @test ε[1] < -0.15
        @test ε[1] > -0.35
        @test ε[2] > 0
        ρ = result.density.data
        integral = sum(ρ) * (lattice.volume / length(ρ))
        @test integral ≈ 1.0 atol = 1e-6
        @test ρ[8, 8, 8] / (1 / lattice.volume) > 20
        @test ρ[2, 2, 2] / (1 / lattice.volume) < 0.1
        @test result.energies.external < -0.3
    end
end
