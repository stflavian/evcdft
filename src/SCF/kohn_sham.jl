"""
Kohn-Sham solver for plane-wave DFT.

Implements the machinery required to solve the Kohn-Sham equations on a
plane-wave basis at the Gamma point:

- Application of the Hamiltonian H = T + V_eff to orbitals in G-space,
  with the local potential applied through FFTs
- Dense Hermitian diagonalization of the Hamiltonian
- Fixed occupations (insulators) or Fermi-Dirac smearing (metals)
- Reconstruction of the electron density from the occupied orbitals

Conventions
-----------
Orbitals are stored as coefficient vectors c over the basis G-vectors,
normalized such that sum(|c|^2) = 1. The real-space orbital is

    psi(r) = (1/sqrt(Omega)) * sum_G c_G exp(i G.r)

and on the FFT grid (N points, cell volume Omega) it is evaluated as

    psi(r_i) = (N / sqrt(Omega)) * ifft(psig)[i]

where psig is the coefficient vector scattered onto the grid. With this
convention the local potential acts in G-space as

    (V psi)_G' = fft(V .* ifft(psig))[G']

and the density is

    rho(r_i) = sum_b f_b |psi_b(r_i)|^2
"""

module KohnSham

using LinearAlgebra
using FFTW

using ..Types: DFTSystem, PlaneWaveBasis, Wavefunction, KohnShamStates,
               KPoint
using ..PlaneWave: fft_forward, fft_backward
using ..Execution: fft3_forward, fft3_backward, to_device, fft4_plan
using ..Pseudopotentials: apply_nonlocal!
using ..LOBPCG: lobpcg

export build_g_index_map, apply_hamiltonian, apply_hamiltonian_block!,
       build_hamiltonian, solve_kohn_sham, compute_occupations,
       find_fermi_energy, compute_density_from_orbitals
export build_hamiltonian_kpoint, solve_kohn_sham_kpoints,
       compute_occupations_kpoints, find_fermi_energy_kpoints,
       is_gamma_only, solve_lobpcg

"""
    Linear indices into the FFT grid for each G vector of the basis.

    The returned map is injective: every G vector of the basis occupies
    a distinct grid slot (0-based frequency g maps to 1-based slot
    mod1(g, n)).
"""
function build_g_index_map(basis::PlaneWaveBasis)::Vector{Int}
    nx, ny, nz = basis.fft_size
    li = LinearIndices((nx, ny, nz))
    return [li[mod1(g[1], nx), mod1(g[2], ny), mod1(g[3], nz)]
            for g in basis.g_vectors]
end

"""
    Scatter orbital coefficients onto a zeroed FFT grid.
"""
function scatter_to_grid!(psig::Array{ComplexF64, 3},
                          c::Vector{ComplexF64},
                          gmap::Vector{Int})
    fill!(psig, zero(ComplexF64))
    psig[gmap] .= c
    return psig
end

"""
    Apply the Kohn-Sham Hamiltonian H = T + V_eff to an orbital.

    Args:
    - c: Orbital coefficients over the basis G-vectors
    - basis: Plane-wave basis
    - v_eff: Effective potential on the real-space FFT grid (Hartree)
    - gmap: G-vector to grid index map (see build_g_index_map)

    Returns:
    - H c in G-space
"""
function apply_hamiltonian(c::Vector{ComplexF64}, basis::PlaneWaveBasis,
                            v_eff::Array{Float64, 3}, gmap::Vector{Int})
    psig = zeros(ComplexF64, basis.fft_size)
    scatter_to_grid!(psig, c, gmap)
    vpsi = FFTW.ifft(psig)
    vpsi .*= v_eff
    out = FFTW.fft(vpsi)
    out_g = out[gmap]
    out_g .+= (basis.g2 ./ 2) .* c
    return out_g
end

"""
    Apply the Kohn-Sham Hamiltonian to a block of orbitals, in place.

    H = T + V_eff (+ V_nl): for each column, scatter to the FFT grid,
    multiply by the effective potential in real space, transform back,
    add the kinetic diagonal, and finally apply the nonlocal
    pseudopotential matrix-free via apply_nonlocal!. This is the
    matrix-free inner product of an iterative eigensolver; it never
    forms the dense Hamiltonian.

    Args:
    - out: Accumulated result (n_g x n_bands), must be zeroed by the
      caller
    - C: Input block (n_g x n_bands)
    - basis, v_eff, gmap: as in apply_hamiltonian
    - nlo: Projector blocks from nonlocal_operators (optional)
    - psig, vpsi: preallocated FFT buffers
"""
function apply_hamiltonian_block!(out::AbstractMatrix{ComplexF64},
                                  C::AbstractMatrix{ComplexF64},
                                  basis::PlaneWaveBasis,
                                  v_eff::AbstractArray{Float64, 3},
                                  gmap::AbstractVector{Int},
                                  nlo=nothing;
                                  kinetic::Union{Nothing, AbstractVector{Float64}}=nothing,
                                  psig=nothing, vpsi=nothing)
    nx, ny, nz = basis.fft_size
    if kinetic === nothing
        kinetic = C isa Array ? basis.g2 ./ 2 : to_device(basis.g2 ./ 2)
    elseif !(C isa Array)
        kinetic = to_device(kinetic)
    end
    n_bands = size(C, 2)
    if !(C isa Array)
        for b in 1:n_bands
            fill!(psig, zero(ComplexF64))
            psig[gmap] .= C[:, b]
            vpsi .= fft3_backward(psig)
            vpsi .*= v_eff
            out[:, b] .= fft3_forward(vpsi)[gmap]
            out[:, b] .+= kinetic .* C[:, b]
        end
    else
        # Batched application: bands are chunked over the Julia
        # threads; each chunk is scattered into a 4D buffer, transformed
        # with one cached plan per call (the batched transform is ~3x
        # faster than per-band FFTs), multiplied by the potential, and
        # transformed back. The chunk body is a separate function so
        # that every concurrent invocation owns its locals.
        chunk = max(cld(n_bands, Threads.nthreads()), 1)
        nchunk = cld(n_bands, chunk)
        function apply_chunk!(t::Int)
            bands_t = ((t - 1) * chunk + 1):min(t * chunk, n_bands)
            nb_t = length(bands_t)
            psig4 = zeros(ComplexF64, nx, ny, nz, nb_t)
            vpsi4 = similar(psig4)
            psigv = reshape(psig4, :, nb_t)
            for (j, b) in enumerate(bands_t)
                psigv[gmap, j] = C[:, b]
            end
            mul!(vpsi4, fft4_plan(size(psig4), false), psig4)
            vpsi4 .*= reshape(v_eff, nx, ny, nz, 1)
            mul!(psig4, fft4_plan(size(psig4), true), vpsi4)
            outv = reshape(psig4, :, nb_t)
            out[:, bands_t] .= outv[gmap, :]
            out[:, bands_t] .+= kinetic .* C[:, bands_t]
            return nothing
        end
        Threads.@threads for t in 1:nchunk
            apply_chunk!(t)
        end
    end
    if nlo !== nothing
        apply_nonlocal!(out, C, nlo)
    end
    return out
end

"""
    Build the dense Hermitian Hamiltonian matrix in the G-vector basis.

    Column j is obtained by applying the Hamiltonian to the j-th unit
    vector. Practical for basis sets of up to a few thousand G-vectors.
"""
function build_hamiltonian(basis::PlaneWaveBasis, v_eff::Array{Float64, 3},
                           v_nl::Union{Nothing, Hermitian{ComplexF64, Matrix{ComplexF64}}}=nothing)
    gmap = build_g_index_map(basis)
    n = basis.n_g
    H = zeros(ComplexF64, n, n)
    e = zeros(ComplexF64, n)
    for j in 1:n
        e[j] = 1.0
        H[:, j] .= apply_hamiltonian(e, basis, v_eff, gmap)
        e[j] = 0.0
    end
    if v_nl !== nothing
        H .+= v_nl
    end
    return Hermitian((H + H') ./ 2)
end

"""
    Occupations and Fermi energy for a set of eigenvalues.

    For temperature <= 0 the filling is fixed: doubly occupied bands up
    to the electron count, a singly occupied band for an odd electron
    number. For temperature > 0 a Fermi-Dirac distribution with the
    chemical potential fixed by the electron count is used.
"""
function compute_occupations(eigenvalues::Vector{Float64}, n_electrons::Int,
                             temperature::Float64=0.0)
    n_bands = length(eigenvalues)
    occupations = zeros(Float64, n_bands)

    if temperature <= 0.0
        n_occ = div(n_electrons, 2)
        if n_occ + (isodd(n_electrons) ? 1 : 0) > n_bands
            error("Basis too small: cannot accommodate $n_electrons electrons in $n_bands bands")
        end
        occupations[1:n_occ] .= 2.0
        if isodd(n_electrons)
            occupations[n_occ + 1] = 1.0
            fermi = eigenvalues[n_occ + 1]
        else
            fermi = n_occ >= 1 ? eigenvalues[n_occ] : eigenvalues[1]
        end
    else
        fermi = find_fermi_energy(eigenvalues, n_electrons, temperature)
        for b in 1:n_bands
            occupations[b] = 2.0 / (1.0 + exp((eigenvalues[b] - fermi) / temperature))
        end
    end

    return occupations, fermi
end

"""
    Fermi (chemical potential) energy for Fermi-Dirac smearing, located
    by bisection such that the occupations sum to the electron count.
"""
function find_fermi_energy(eigenvalues::Vector{Float64}, n_electrons::Int,
                           temperature::Float64)
    margin = 20.0 * temperature + 1.0
    lo = minimum(eigenvalues) - margin
    hi = maximum(eigenvalues) + margin

    for _ in 1:200
        mid = (lo + hi) / 2
        n_filled = sum(2.0 / (1.0 + exp((ε - mid) / temperature)) for ε in eigenvalues)
        if n_filled > n_electrons
            hi = mid
        else
            lo = mid
        end
    end

    return (lo + hi) / 2
end

"""
    Electron density on the FFT grid from occupied orbitals.

    rho(r) = sum_b f_b |psi_b(r)|^2

    Args:
    - basis: Plane-wave basis
    - coefficients: G-space coefficient matrix (n_g x n_bands)
    - occupations: Occupation number per band
    - gmap: G-vector to grid index map

    Returns:
    - Density on the real-space grid (Bohr^-3)
"""
function compute_density_from_orbitals(basis::PlaneWaveBasis,
                                        coefficients::Matrix{ComplexF64},
                                        occupations::Vector{Float64},
                                        gmap::Vector{Int})
    nx, ny, nz = basis.fft_size
    ngrid = nx * ny * nz
    volume = basis.lattice.volume
    n_bands = size(coefficients, 2)

    density = zeros(Float64, nx, ny, nz)
    bands = [b for b in 1:n_bands if occupations[b] != 0.0]
    isempty(bands) && return density

    # Batched reconstruction: occupied bands are chunked over the
    # Julia threads; each chunk is scattered into a 4D buffer and
    # transformed with one cached plan per call. The chunk body is a
    # separate function so that every concurrent invocation owns its
    # locals.
    chunk = max(cld(length(bands), Threads.nthreads()), 1)
    nchunk = cld(length(bands), chunk)
    partials = [zeros(Float64, nx, ny, nz) for _ in 1:nchunk]
    function density_chunk!(t::Int)
        bands_t = bands[((t - 1) * chunk + 1):min(t * chunk, end)]
        nb_t = length(bands_t)
        psig = zeros(ComplexF64, nx, ny, nz, nb_t)
        psigv = reshape(psig, :, nb_t)
        for (j, b) in enumerate(bands_t)
            psigv[gmap, j] = coefficients[:, b]
        end
        psir = fft3_backward(psig)
        psir .*= (ngrid / sqrt(volume))
        rho_t = partials[t]
        for (j, b) in enumerate(bands_t)
            rho_t .+= occupations[b] .* abs2.(view(psir, :, :, :, j))
        end
        return nothing
    end
    Threads.@threads for t in 1:nchunk
        density_chunk!(t)
    end
    for rho_t in partials
        density .+= rho_t
    end

    return density
end

"""
    Kinetic energy sum_b f_b <psi_b| -1/2 laplacian |psi_b> (Hartree).
"""
function kinetic_energy_sum(basis::PlaneWaveBasis,
                            coefficients::Matrix{ComplexF64},
                            occupations::Vector{Float64})
    n_bands = size(coefficients, 2)
    ekin = 0.0
    for b in 1:n_bands
        occupations[b] == 0.0 && continue
        c = coefficients[:, b]
        ekin += occupations[b] * real(dot(c, (basis.g2 ./ 2) .* c))
    end
    return ekin
end

"""
    Solve the Kohn-Sham eigenproblem for a system and effective potential.

    Diagonalizes H = T + V_eff in the plane-wave basis at Gamma,
    determines occupations, and reconstructs the density.

    Returns a NamedTuple with:
    - eigenvalues: Band eigenvalues (Hartree), sorted ascending
    - coefficients: G-space coefficient matrix (n_g x n_bands)
    - real_wavefunctions: Real-space orbitals on the FFT grid
    - occupations: Occupation numbers
    - fermi_energy: Fermi energy (Hartree)
    - kinetic_energy: Sum of occupied band kinetic energies (Hartree)
    - density: Reconstructed electron density (Bohr^-3)
"""
function solve_kohn_sham(system::DFTSystem, v_eff::Array{Float64, 3},
                           v_nl::Union{Nothing, Hermitian{ComplexF64, Matrix{ComplexF64}}}=nothing;
                           n_electrons::Int=system.electrons,
                           eigensolver::String="dense",
                           nlo=nothing,
                           coeff_guess::Union{Nothing, Matrix{ComplexF64}}=nothing,
                           lobpcg_tol::Float64=1e-8,
                           lobpcg_maxiter::Int=200,
                           device::String="cpu")
    basis = system.basis
    if !(basis isa PlaneWaveBasis)
        error("Kohn-Sham solver requires a plane wave basis")
    end
    if n_electrons < 0
        error("System has a negative electron count")
    end

    gmap = build_g_index_map(basis)

    if eigensolver == "lobpcg"
        n_occ = (n_electrons + 1) ÷ 2
        n_extra = max(4, ceil(Int, 0.1 * n_occ))
        system.temperature > 0 && (n_extra += 10)
        n_bands = min(basis.n_g, n_occ + n_extra)
        eigenvalues, coefficients, info =
            solve_lobpcg(system, v_eff, nlo, gmap, n_bands; n_electrons,
                         coeff_guess, tol=lobpcg_tol,
                         maxiter=lobpcg_maxiter, device=device)
    elseif lowercase(eigensolver) in ("dense", "lapack")
        H = build_hamiltonian(basis, v_eff, v_nl)
        eigenvalues, coefficients = eigen(H)
    else
        error("Unknown eigensolver: $eigensolver (supported: dense, lobpcg)")
    end

    occupations, fermi = compute_occupations(eigenvalues, n_electrons,
                                             system.temperature)

    density = compute_density_from_orbitals(basis, coefficients,
                                              occupations, gmap)
    ekin = kinetic_energy_sum(basis, coefficients, occupations)

    enl = 0.0
    if eigensolver == "lobpcg" && nlo !== nothing
        vc = zeros(ComplexF64, size(coefficients))
        apply_nonlocal!(vc, coefficients, nlo)
        for b in 1:size(coefficients, 2)
            enl += occupations[b] * real(dot(coefficients[:, b], vc[:, b]))
        end
    elseif v_nl !== nothing
        hpsi = v_nl * coefficients
        for b in 1:size(coefficients, 2)
            enl += occupations[b] * real(dot(coefficients[:, b], hpsi[:, b]))
        end
    end

    n_bands = size(coefficients, 2)
    ngrid = prod(basis.fft_size)
    volume = basis.lattice.volume
    real_wavefunctions = Vector{Array{ComplexF64, 3}}(undef, n_bands)
    psig = zeros(ComplexF64, basis.fft_size)
    for b in 1:n_bands
        scatter_to_grid!(psig, coefficients[:, b], gmap)
        psir = FFTW.ifft(psig)
        psir .*= (ngrid / sqrt(volume))
        real_wavefunctions[b] = copy(psir)
    end

    return (eigenvalues = eigenvalues,
            coefficients = coefficients,
            real_wavefunctions = real_wavefunctions,
            occupations = occupations,
            fermi_energy = fermi,
            kinetic_energy = ekin,
            nonlocal_energy = enl,
            density = density)
end

"""
    Solve the lowest n_bands eigenpairs of H = T + V_eff + V_nl with
    the matrix-free LOBPCG eigensolver.

    The preconditioner is the standard plane-wave diagonal choice
    1/(T - lambda), clamped from below; the initial guess is the
    coefficient matrix of the previous SCF iteration when available
    and of matching size, otherwise the lowest-kinetic-energy plane
    waves.

    Returns (eigenvalues, coefficients, info).
"""
function solve_lobpcg(system::DFTSystem, v_eff::Array{Float64, 3},
                      nlo, gmap::Vector{Int}, n_bands::Int;
                      n_electrons::Int,
                      coeff_guess::Union{Nothing, Matrix{ComplexF64}},
                      tol::Float64, maxiter::Int,
                      device::String="cpu",
                      kinetic::Union{Nothing, Vector{Float64}}=nothing)
    basis = system.basis
    ng = length(gmap)
    kinetic = kinetic === nothing ? basis.g2 ./ 2 : kinetic
    on_gpu = device == "gpu"

    # On the GPU the eigensolver runs resident on the device: potential,
    # G-index map, projector blocks and buffers are CuArrays (no-ops on
    # CPU, where to_device is the identity).
    v_eff_d = on_gpu ? to_device(v_eff) : v_eff
    gmap_d = on_gpu ? to_device(gmap) : gmap
    nlo_d = (on_gpu && nlo !== nothing) ?
            [(to_device(B), h) for (B, h) in nlo] : nlo

    psig = on_gpu ? to_device(zeros(ComplexF64, basis.fft_size)) :
                    zeros(ComplexF64, basis.fft_size)
    vpsi = on_gpu ? to_device(zeros(ComplexF64, basis.fft_size)) :
                    zeros(ComplexF64, basis.fft_size)
    function apply_A!(Y, X)
        fill!(Y, zero(ComplexF64))
        apply_hamiltonian_block!(Y, X, basis, v_eff_d, gmap_d, nlo_d;
                                 kinetic=kinetic, psig=psig, vpsi=vpsi)
    end
    function precondition!(W, R, λs)
        for j in 1:size(R, 2)
            denom = max.(kinetic .- λs[j], 0.15 * (1.0 + abs(λs[j])))
            W[:, j] .= R[:, j] ./ (on_gpu ? to_device(denom) : denom)
        end
    end

    X0 = nothing
    if coeff_guess !== nothing && size(coeff_guess) == (ng, n_bands)
        X0 = on_gpu ? to_device(coeff_guess) : coeff_guess
    else
        X0 = zeros(ComplexF64, ng, n_bands)
        order = sortperm(kinetic)
        for b in 1:n_bands
            X0[order[b], b] = 1.0
        end
        X0 = on_gpu ? to_device(X0) : X0
    end

    λ, X, info = lobpcg(apply_A!, ng, n_bands;
                        precond=precondition!, X0=X0,
                        tol=tol, maxiter=maxiter)
    # Back on the host: everything after the eigensolver (density,
    # occupations, energies) runs on CPU arrays.
    return λ, Array(X), info
end

"""
    Store the solution of solve_kohn_sham into a KohnShamStates object.
"""
function store_states!(states::KohnShamStates, solution)
    n_store = min(states.n_bands, length(solution.eigenvalues))
    for b in 1:n_store
        states.wavefunctions[b] = Wavefunction(solution.real_wavefunctions[b],
                                                solution.eigenvalues[b],
                                                solution.occupations[b], b)
    end
    states.eigenvalues[1:n_store] = solution.eigenvalues[1:n_store]
    states.fermi_energy = solution.fermi_energy
    states.coefficients = solution.coefficients
    return states
end

"""
    True when the system samples only the Gamma point (the default),
    in which case the single-point solver path is exact.
"""
function is_gamma_only(system::DFTSystem)::Bool
    return length(system.kpoints) == 1 &&
           all(iszero, system.kpoints[1].coordinate)
end

"""
    Dense Hermitian Hamiltonian H(k) = |G+k|^2/2 + V_eff + V_nl(k) in
    the plane-wave set of a k-point.

    Same construction as build_hamiltonian, with the k-point kinetic
    energies and G-index map. Practical for a few thousand plane
    waves per k-point.
"""
function build_hamiltonian_kpoint(kpoint::KPoint, v_eff::Array{Float64, 3},
                                   v_nl::Union{Nothing, Hermitian{ComplexF64, Matrix{ComplexF64}}}=nothing;
                                   psig_buffer=nothing)
    n = kpoint.n_g
    gmap = kpoint.gmap
    kinetic = kpoint.kinetic
    H = zeros(ComplexF64, n, n)
    psig = psig_buffer === nothing ? zeros(ComplexF64, size(v_eff)) : psig_buffer
    nx, ny, nz = size(v_eff)
    li = LinearIndices((nx, ny, nz))
    for j in 1:n
        fill!(psig, zero(ComplexF64))
        psig[gmap] .= [i == j ? 1.0 : 0.0 for i in 1:n]
        vpsi = FFTW.ifft(psig)
        vpsi .*= v_eff
        out = FFTW.fft(vpsi)
        H[:, j] .= out[gmap]
        H[:, j] .+= kinetic .* (1:n .== j)
    end
    if v_nl !== nothing
        H .+= v_nl
    end
    return Hermitian((H + H') ./ 2)
end

"""
    Occupations and Fermi energy over a Brillouin-zone sample.

    The occupation convention matches the Gamma-point solver: a fully
    occupied band carries 2 electrons (spin up and down), so the
    electron count is sum_k w_k sum_b f_bk with f in [0, 2]. For
    temperature <= 0 the filling is exact: the (k, band) eigenvalues
    are filled in ascending order until the electron count is reached,
    with the last level split fractionally when the count lands inside
    a weight step. For temperature > 0 a common Fermi level is located
    by bisection over the weighted eigenvalue set.

    Returns (occupations per k-point, Fermi energy).
"""
function compute_occupations_kpoints(eigenvalues::Vector{Vector{Float64}},
                                     weights::Vector{Float64},
                                     n_electrons::Int,
                                     temperature::Float64=0.0)
    n_k = length(eigenvalues)
    n_k == length(weights) ||
        error("K-point count mismatch: $(length(weights)) weights for $n_k k-points")
    occupations = [zeros(Float64, length(ev)) for ev in eigenvalues]

    if temperature <= 0.0
        pairs = sortperm(vcat(eigenvalues...))
        flat = vcat(eigenvalues...)
        flat_k = vcat([[ik for _ in ev] for (ik, ev) in enumerate(eigenvalues)]...)
        flat_b = vcat([[b for b in eachindex(ev)] for ev in eigenvalues]...)
        filled = 0.0
        fermi = isempty(flat) ? 0.0 : flat[pairs[1]]
        for p in pairs
            w = weights[flat_k[p]]
            if filled + 2.0 * w <= n_electrons
                occupations[flat_k[p]][flat_b[p]] = 2.0
                filled += 2.0 * w
                fermi = flat[p]
                filled >= n_electrons - 1e-12 && break
            else
                remaining = n_electrons - filled
                occupations[flat_k[p]][flat_b[p]] = remaining / w
                fermi = flat[p]
                filled = n_electrons
                break
            end
        end
        filled < n_electrons - 1e-12 &&
            error("Basis too small: cannot accommodate $n_electrons " *
                  "electrons in the k-point sample")
        return occupations, fermi
    end

    fermi = find_fermi_energy_kpoints(eigenvalues, weights, n_electrons,
                                     temperature)
    for ik in 1:n_k
        for b in eachindex(eigenvalues[ik])
            occupations[ik][b] =
                2.0 / (1.0 + exp((eigenvalues[ik][b] - fermi) / temperature))
        end
    end
    return occupations, fermi
end

"""
    Common Fermi level of a k-point sample under Fermi-Dirac smearing,
    located by bisection such that the weighted occupations sum to the
    electron count.
"""
function find_fermi_energy_kpoints(eigenvalues::Vector{Vector{Float64}},
                                   weights::Vector{Float64},
                                   n_electrons::Int, temperature::Float64)
    margin = 20.0 * temperature + 1.0
    lo = minimum(minimum.(eigenvalues)) - margin
    hi = maximum(maximum.(eigenvalues)) + margin

    for _ in 1:200
        mid = (lo + hi) / 2
        n_filled = 0.0
        for ik in eachindex(eigenvalues)
            for e in eigenvalues[ik]
                n_filled += weights[ik] *
                            2.0 / (1.0 + exp((e - mid) / temperature))
            end
        end
        if n_filled > n_electrons
            hi = mid
        else
            lo = mid
        end
    end

    return (lo + hi) / 2
end

"""
    Solve the Kohn-Sham eigenproblem over a k-point sample.

    For each k-point the eigenproblem H(k) = |G+k|^2/2 + V_eff +
    V_nl(k) is solved in that k-point's plane-wave set (dense or
    matrix-free LOBPCG), a common set of occupations over the weighted
    eigenvalue set is determined, and the density and band energies
    are accumulated with the zone weights:

        rho(r) = sum_k w_k sum_b f_bk |psi_bk(r)|^2

    The real-space orbital of band (k, b) is e^{ik.r} times the
    lattice-periodic part that lives on the FFT grid; the density only
    needs the periodic part because |e^{ik.r}| = 1.

    Args:
    - system: DFTSystem (basis and temperature are used)
    - v_eff: Effective potential on the real-space FFT grid (Hartree)
    - kpoints: K-point sample (weights sum to 1)
    - v_nl_ks: Dense nonlocal Hamiltonians per k-point (dense solver)
    - nlo_ks: Matrix-free projector blocks per k-point (LOBPCG)
    - coeff_guesses: Per-k coefficient matrices of the previous SCF
      iteration as LOBPCG initial guesses

    Returns a NamedTuple with per-k vectors:
    - eigenvalues, coefficients, occupations (per k-point)
    - kpoints: The sampled k-points
    - fermi_energy, kinetic_energy, nonlocal_energy (Hartree)
    - density: Electron density on the FFT grid (Bohr^-3)
"""
function solve_kohn_sham_kpoints(system::DFTSystem, v_eff::Array{Float64, 3},
                                 kpoints::Vector{KPoint};
                                 v_nl_ks=nothing, nlo_ks=nothing,
                                 n_electrons::Int=system.electrons,
                                 eigensolver::String="dense",
                                 coeff_guesses=nothing,
                                 lobpcg_tol::Float64=1e-8,
                                 lobpcg_maxiter::Int=200,
                                 device::String="cpu")
    basis = system.basis
    if !(basis isa PlaneWaveBasis)
        error("Kohn-Sham solver requires a plane wave basis")
    end
    n_electrons >= 0 || error("System has a negative electron count")
    n_k = length(kpoints)
    weights = [k.weight for k in kpoints]

    n_occ = (n_electrons + 1) ÷ 2
    n_extra = max(4, ceil(Int, 0.1 * n_occ))
    system.temperature > 0 && (n_extra += 10)

    eigenvalues = Vector{Vector{Float64}}(undef, n_k)
    coefficients = Vector{Matrix{ComplexF64}}(undef, n_k)
    infos = Vector{Any}(undef, n_k)
    psig_buffer = zeros(ComplexF64, basis.fft_size)
    for ik in 1:n_k
        k = kpoints[ik]
        n_bands = min(k.n_g, n_occ + n_extra)
        if eigensolver == "lobpcg"
            nlo_k = nlo_ks === nothing ? nothing : nlo_ks[ik]
            guess = nothing
            if coeff_guesses !== nothing && coeff_guesses[ik] !== nothing
                guess = size(coeff_guesses[ik]) == (k.n_g, n_bands) ?
                        coeff_guesses[ik] : nothing
            end
            eigenvalues[ik], coefficients[ik], infos[ik] =
                solve_lobpcg(system, v_eff, nlo_k, k.gmap, n_bands;
                             n_electrons=n_electrons,
                             coeff_guess=guess, tol=lobpcg_tol,
                             maxiter=lobpcg_maxiter, device=device,
                             kinetic=k.kinetic)
        elseif lowercase(eigensolver) in ("dense", "lapack")
            v_nl_k = v_nl_ks === nothing ? nothing : v_nl_ks[ik]
            H = build_hamiltonian_kpoint(k, v_eff, v_nl_k;
                                          psig_buffer=psig_buffer)
            ev, C = eigen(H)
            eigenvalues[ik] = ev
            coefficients[ik] = C
            infos[ik] = nothing
        else
            error("Unknown eigensolver: $eigensolver (supported: dense, lobpcg)")
        end
    end

    occupations, fermi = compute_occupations_kpoints(eigenvalues, weights,
                                                      n_electrons,
                                                      system.temperature)

    density = zeros(Float64, basis.fft_size)
    ekin = 0.0
    enl = 0.0
    for ik in 1:n_k
        k = kpoints[ik]
        w = k.weight
        density .+= compute_density_from_orbitals(basis, coefficients[ik],
                                                   occupations[ik] .* w,
                                                   k.gmap)
        nlo_k = (eigensolver == "lobpcg" && nlo_ks !== nothing) ?
                nlo_ks[ik] : nothing
        vc = (nlo_k !== nothing) ? zeros(ComplexF64, size(coefficients[ik])) : nothing
        nlo_k !== nothing && apply_nonlocal!(vc, coefficients[ik], nlo_k)
        hpsi = (v_nl_ks !== nothing && v_nl_ks[ik] !== nothing) ?
               v_nl_ks[ik] * coefficients[ik] : nothing
        for b in eachindex(occupations[ik])
            f = occupations[ik][b]
            f == 0.0 && continue
            c = coefficients[ik][:, b]
            ekin += w * f * real(dot(c, k.kinetic .* c))
            if nlo_k !== nothing
                enl += w * f * real(dot(c, vc[:, b]))
            elseif hpsi !== nothing
                enl += w * f * real(dot(c, hpsi[:, b]))
            end
        end
    end

    return (eigenvalues = eigenvalues,
            coefficients = coefficients,
            occupations = occupations,
            kpoints = kpoints,
            infos = infos,
            fermi_energy = fermi,
            kinetic_energy = ekin,
            nonlocal_energy = enl,
            density = density)
end

end # module KohnSham
