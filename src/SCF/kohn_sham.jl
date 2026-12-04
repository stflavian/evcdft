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

using ..Types: DFTSystem, PlaneWaveBasis, Wavefunction, KohnShamStates
using ..PlaneWave: fft_forward, fft_backward
using ..Execution: fft3_forward, fft3_backward, to_device
using ..Pseudopotentials: apply_nonlocal!
using ..LOBPCG: lobpcg

export build_g_index_map, apply_hamiltonian, apply_hamiltonian_block!,
       build_hamiltonian, solve_kohn_sham, compute_occupations,
       find_fermi_energy, compute_density_from_orbitals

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
                                  psig=nothing, vpsi=nothing)
    nx, ny, nz = basis.fft_size
    kinetic = C isa Array ? basis.g2 ./ 2 : to_device(basis.g2 ./ 2)
    n_bands = size(C, 2)
    nthreads = Threads.nthreads()
    if (nthreads == 1 || !(C isa Array)) && psig !== nothing && vpsi !== nothing
        for b in 1:n_bands
            fill!(psig, zero(ComplexF64))
            psig[gmap] .= C[:, b]
            vpsi .= fft3_backward(psig)
            vpsi .*= v_eff
            out[:, b] .= fft3_forward(vpsi)[gmap]
            out[:, b] .+= kinetic .* C[:, b]
        end
    else
        ntask = Threads.nthreads()
        chunks = collect(Iterators.partition(1:n_bands, cld(n_bands, ntask)))
        buffers = [(zeros(ComplexF64, nx, ny, nz), zeros(ComplexF64, nx, ny, nz))
                   for _ in 1:length(chunks)]
        Threads.@threads for t in 1:length(chunks)
            psig_t, vpsi_t = buffers[t]
            for b in chunks[t]
                fill!(psig_t, zero(ComplexF64))
                psig_t[gmap] .= C[:, b]
                vpsi_t .= fft3_backward(psig_t)
                vpsi_t .*= v_eff
                out[:, b] .= fft3_forward(vpsi_t)[gmap]
                out[:, b] .+= kinetic .* C[:, b]
            end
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

    ntask = Threads.nthreads()
    bands = [b for b in 1:n_bands if occupations[b] != 0.0]
    chunks = collect(Iterators.partition(bands, cld(max(length(bands), 1), ntask)))
    partials = [zeros(Float64, nx, ny, nz) for _ in 1:length(chunks)]
    Threads.@threads for t in 1:length(chunks)
        rho_t = partials[t]
        psig = zeros(ComplexF64, nx, ny, nz)
        for b in chunks[t]
            fill!(psig, zero(ComplexF64))
            scatter_to_grid!(psig, coefficients[:, b], gmap)
            psir = fft3_backward(psig)
            psir .*= (ngrid / sqrt(volume))
            rho_t .+= occupations[b] .* abs2.(psir)
        end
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
                      device::String="cpu")
    basis = system.basis
    ng = basis.n_g
    kinetic = basis.g2 ./ 2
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
                                 psig=psig, vpsi=vpsi)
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
        order = sortperm(basis.g2)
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

end # module KohnSham
