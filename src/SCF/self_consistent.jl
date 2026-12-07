"""
Self-consistent field (SCF) loop for DFT calculations.

This module implements the basic SCF loop for solving the Kohn-Sham equations.
"""

module SelfConsistent

using LinearAlgebra
using FFTW
using ..Types: DFTSystem, Lattice, PlaneWaveBasis, ElectronDensity, 
                ElectronDensityReciprocal, KohnShamPotential, EnergyComponents, SCFParameters
using ..PlaneWave: compute_hartree_potential, compute_hartree_energy, fft_forward, fft_backward
using ..XCFunctionals: compute_lda_xc
using ..PBE: compute_pbe_xc
using ..Pseudopotentials: build_external_potential!, nonlocal_matrix,
                           nonlocal_operators, valence_electron_count,
                           nonlocal_operators_kpoint, nonlocal_matrix_kpoint
using ..Ewald: ion_ion_energy
using ..KohnSham: solve_kohn_sham, store_states!, solve_kohn_sham_kpoints,
                  is_gamma_only
using ..Execution: backend_key, gpu_hook, configure_threads!

"""
    Pseudopotential parameter family matching the XC functional of a
    system ("PBE" GTH parameters for PBE calculations, "PADE" for LDA).
"""
function pp_functional(system::DFTSystem)
    if system.xc_functional in ("PBE", "GGA-PBE")
        return "PBE"
    end
    return "PADE"
end

"""
    Exchange-correlation energy and potential for a system, dispatched
    on its xc_functional field. Returns (energy, potential).
"""
function compute_xc(system::DFTSystem)
    if system.xc_functional in ("PBE", "GGA-PBE")
        return compute_pbe_xc(system.density, system.basis)
    elseif lowercase(system.xc_functional) in ("lda-pz", "lda", "pz")
        return compute_lda_xc(system.density, system.lattice.volume)
    end
    error("Unsupported XC functional: $(system.xc_functional) " *
          "(supported: LDA-PZ, PBE)")
end

# Device and eigensolver resolved for the current run (the GPU path
# switches the dense eigensolver to LOBPCG and scf_iteration! reads
# these).
const RESOLVED_DEVICE = Ref{String}("cpu")
const RESOLVED_EIGENSOLVER = Ref{String}("dense")

# Per-k coefficient matrices of the previous SCF iteration, reused as
# LOBPCG initial guesses on k-point grids. Reset by run_scf!.
const K_COEFF_CACHE = Ref{Any}(nothing)

# Density-independent quantities hoisted out of the SCF loop: the ionic
# external potential, the KB projector blocks (or the dense nonlocal
# matrix, per k-point). They are built once per run_scf! call; a direct
# scf_iteration! call builds them on demand.
const CACHED_EXTERNAL = Ref{Bool}(false)
const CACHED_NLO = Ref{Any}(nothing)
const CACHED_V_NL = Ref{Any}(nothing)
const CACHED_NLO_KS = Ref{Any}(nothing)
const CACHED_V_NL_KS = Ref{Any}(nothing)

"""
    Build the density-independent external potential and nonlocal
    operators for a run, filling the module caches. Returns the
    pseudopotential parameter family used, or nothing for jellium.
"""
function build_invariants!(system::DFTSystem, eigensolver::String)
    system.atomic_system === nothing && return nothing
    pp_func = pp_functional(system)
    build_external_potential!(system; functional=pp_func)
    CACHED_EXTERNAL[] = true
    if is_gamma_only(system)
        if eigensolver == "lobpcg"
            CACHED_NLO[] = nonlocal_operators(system; functional=pp_func)
            CACHED_V_NL[] = nothing
        else
            CACHED_V_NL[] = nonlocal_matrix(system; functional=pp_func)
            CACHED_NLO[] = nothing
        end
    elseif eigensolver == "lobpcg"
        CACHED_NLO_KS[] = [nonlocal_operators_kpoint(system, k;
                                 functional=pp_func) for k in system.kpoints]
        CACHED_V_NL_KS[] = nothing
    else
        CACHED_V_NL_KS[] = [nonlocal_matrix_kpoint(system, k;
                                functional=pp_func) for k in system.kpoints]
        CACHED_NLO_KS[] = nothing
    end
    return pp_func
end

# Export the main functions
export run_scf!, self_consistent_field, initialize_uniform_density
export initialize_density, compute_density, compute_total_energy
export linear_mixing, kerker_mixing, apply_mixing
export pulay_mixing, pulay_reset!
export scf_iteration!, check_convergence
export last_scf_iterations

"""
    Mix two densities using linear mixing.
    
    Args:
    - density_new: New density
    - density_old: Old density
    - alpha: Mixing parameter (0 < alpha < 1)
    
    Returns:
    - density_mixed: Mixed density
"""
function linear_mixing(density_new::Array{Float64, 3}, density_old::Array{Float64, 3}, alpha::Float64)
    return alpha * density_new + (1.0 - alpha) * density_old
end

"""
    Simple density mixing (Kerker-style).
    
    Args:
    - density_new: New density
    - density_old: Old density
    - alpha: Mixing parameter
    
    Returns:
    - density_mixed: Mixed density
"""
function kerker_mixing(density_new::Array{Float64, 3}, density_old::Array{Float64, 3}, alpha::Float64)
    # For now, use linear mixing
    # Kerker mixing would involve screening in reciprocal space
    return linear_mixing(density_new, density_old, alpha)
end

"""
    History of the Pulay (DIIS) density mixing: the linearly mixed
    input densities and their SCF residuals (F(rho) - rho).
"""
mutable struct PulayHistory
    rhos::Vector{Vector{Float64}}
    residuals::Vector{Vector{Float64}}
end

const PULAY_HISTORY = 8
const PULAY_STATE = Ref{Any}(nothing)

# Iterations used by the last run_scf! (0 before a run)
const LAST_SCF_ITERATIONS = Ref{Int}(0)

"""
    Number of SCF iterations used by the last run_scf! call.
"""
last_scf_iterations() = LAST_SCF_ITERATIONS[]

"""
    Clear the Pulay mixing history (called at the start of every
    run_scf!, since the history belongs to one SCF run).
"""
function pulay_reset!()
    PULAY_STATE[] = nothing
    return nothing
end

"""
    Pulay (DIIS) density mixing.

    Each SCF iteration stores the linearly mixed input density
    rho_i = alpha*F(rho_in) + (1-alpha)*rho_in together with its SCF
    residual r_i = F(rho_in) - rho_in. The next input density is the
    linear combination sum_i c_i rho_i with sum(c) = 1 that minimizes
    the residual norm sum_i c_i r_i, solved from the small m x m
    Gram system (m the history length). This typically cuts the SCF
    iteration count several-fold compared to plain linear mixing, at
    the same converged result.

    The history restarts when the residual norm degrades by more than
    a factor of two (slope changes early in the run).
"""
function pulay_mixing(density_new::Array{Float64, 3},
                      density_old::Array{Float64, 3}, alpha::Float64)
    residual = vec(density_new .- density_old)
    rho_mixed = vec(linear_mixing(density_new, density_old, alpha))

    state = PULAY_STATE[]
    if state === nothing || norm(residual) > 2 * norm(state.residuals[end])
        state = PulayHistory([rho_mixed], [residual])
    else
        push!(state.rhos, rho_mixed)
        push!(state.residuals, residual)
        if length(state.rhos) > PULAY_HISTORY
            popfirst!(state.rhos)
            popfirst!(state.residuals)
        end
    end
    PULAY_STATE[] = state

    m = length(state.residuals)
    next_rho = state.rhos[end]
    if m > 1
        B = [dot(a, b) for a in state.residuals, b in state.residuals]
        regularizer = 1e-12 * tr(B) / m + 1e-300
        A = [2 .* B + regularizer * I ones(m); ones(1, m) 0.0]
        rhs = vcat(zeros(m), 1.0)
        sol = A \ rhs
        c = sol[1:m]
        next_rho = sum(c[i] * state.rhos[i] for i in 1:m)
    end

    return reshape(next_rho, size(density_old))
end

"""
    Apply density mixing based on the mixing type.
    
    Args:
    - density_new: New density
    - density_old: Old density
    - params: SCFParameters
    
    Returns:
    - density_mixed: Mixed density
"""
function apply_mixing(density_new::Array{Float64, 3}, density_old::Array{Float64, 3}, params::SCFParameters)
    if lowercase(params.mixing_type) == "kerker"
        return kerker_mixing(density_new, density_old, params.mixing_parameter)
    else
        # Default to linear mixing (pulay is handled by run_scf!,
        # which owns the history state)
        return linear_mixing(density_new, density_old, params.mixing_parameter)
    end
end

"""
    Compute the total electron density from Kohn-Sham orbitals.
    
    For a uniform electron gas or single orbital:
    ρ(r) = Σ |ψ_i(r)|² * f_i
    where f_i is the occupation number.
    
    Args:
    - wavefunctions: Array of wavefunctions in real space
    - occupations: Array of occupation numbers
    
    Returns:
    - density: Electron density in real space
"""
function compute_density(wavefunctions::Vector{Array{Float64, 3}}, occupations::Vector{Float64})
    nx, ny, nz = size(wavefunctions[1])
    density = zeros(Float64, nx, ny, nz)
    
    for (i, (psi, occ)) in enumerate(zip(wavefunctions, occupations))
        density .+= occ .* abs2.(psi)
    end
    
    return density
end

"""
    Initialize the electron density (e.g., uniform density for jellium).
    
    Args:
    - system: DFTSystem
    
    Returns:
    - density: Initial electron density
"""
function initialize_density(system::DFTSystem)
    nx, ny, nz = system.density.grid_size
    volume = system.lattice.volume
    n_electrons = system.electrons
    
    # Uniform density for jellium
    uniform_density = n_electrons / volume
    
    # Create uniform density array
    density = ElectronDensity((nx, ny, nz))
    density.data .= uniform_density
    
    return density
end

"""
    Initialize the electron density for a uniform electron gas.
    
    Args:
    - system: DFTSystem
    
    Returns:
    - density: Uniform electron density
"""
function initialize_uniform_density(system::DFTSystem)
    nx, ny, nz = system.density.grid_size
    volume = system.lattice.volume
    n_electrons = system.electrons
    
    # Uniform density
    uniform_density = n_electrons / volume
    
    # Fill the density array
    system.density.data .= uniform_density
    
    return system.density
end

"""
    Compute the total energy from the current density and potential.
    
    Args:
    - system: DFTSystem
    
    Returns:
    - total_energy: Total energy (Hartree)
"""
function compute_total_energy(system::DFTSystem)
    volume = system.lattice.volume
    
    # For now, compute only Hartree and XC energies
    # Kinetic energy would require wavefunctions
    
    # Hartree energy
    hartree_potential = compute_hartree_potential(system.density, system.basis)
    hartree_energy = compute_hartree_energy(system.density.data, hartree_potential, volume)
    
    # XC energy
    xc_energy, xc_potential = compute_xc(system)
    
    # Total energy (simplified - missing kinetic energy)
    total_energy = hartree_energy + xc_energy
    
    return total_energy
end

"""
    Check if the SCF calculation has converged.
    
    Args:
    - system: DFTSystem
    - params: SCFParameters
    - old_energy: Energy from previous iteration
    - old_density: Density from previous iteration
    
    Returns:
    - is_converged: Boolean indicating convergence
"""
function check_convergence(system::DFTSystem, params::SCFParameters, 
                          old_energy::Float64, old_density::Array{Float64, 3})
    # Check energy convergence
    energy_diff = abs(system.energies.total - old_energy)
    if energy_diff > params.energy_tolerance
        return false
    end
    
    # Check density convergence
    density_diff = maximum(abs.(system.density.data - old_density))
    if density_diff > params.density_tolerance
        return false
    end
    
    return true
end

"""
    Run a single SCF iteration.
    
    Solves the Kohn-Sham eigenproblem for the current effective
    potential, rebuilds the density from the occupied orbitals, and
    assembles the energy components.
    
    For the uniform electron gas (jellium) the positive background
    cancels the Hartree G=0 term, and the self-consistent density is
    uniform; the general path is identical and reduces to it.
    
    Args:
    - system: DFTSystem
    - params: SCFParameters
    
    Returns:
    - new_energy: Total energy after this iteration
    - new_density: New electron density on the FFT grid
"""
function scf_iteration!(system::DFTSystem, params::SCFParameters)
    volume = system.lattice.volume
    n_electrons = system.electrons
    
    if !(system.basis isa PlaneWaveBasis)
        error("SCF requires a plane wave basis")
    end
    
    # Ionic (pseudopotential) external potential and electron count.
    # For jellium the external potential stays zero. The external
    # potential and the nonlocal operators are density-independent;
    # run_scf! builds them once, and a standalone call builds them
    # through build_invariants!.
    v_nl = nothing
    nlo = nothing
    nlo_ks = nothing
    v_nl_ks = nothing
    n_electrons = system.electrons
    eigensolver = RESOLVED_EIGENSOLVER[]
    if system.atomic_system !== nothing
        pp_func = pp_functional(system)
        if !CACHED_EXTERNAL[]
            build_external_potential!(system; functional=pp_func)
        end
        if is_gamma_only(system)
            if eigensolver == "lobpcg"
                nlo = CACHED_NLO[]
                if nlo === nothing
                    nlo = nonlocal_operators(system; functional=pp_func)
                    CACHED_NLO[] = nlo
                end
            else
                v_nl = CACHED_V_NL[]
                if v_nl === nothing
                    v_nl = nonlocal_matrix(system; functional=pp_func)
                    CACHED_V_NL[] = v_nl
                end
            end
        elseif eigensolver == "lobpcg"
            nlo_ks = CACHED_NLO_KS[]
            if nlo_ks === nothing
                nlo_ks = [nonlocal_operators_kpoint(system, k;
                             functional=pp_func) for k in system.kpoints]
                CACHED_NLO_KS[] = nlo_ks
            end
        else
            v_nl_ks = CACHED_V_NL_KS[]
            if v_nl_ks === nothing
                v_nl_ks = [nonlocal_matrix_kpoint(system, k;
                            functional=pp_func) for k in system.kpoints]
                CACHED_V_NL_KS[] = v_nl_ks
            end
        end
        n_electrons = valence_electron_count(system; functional=pp_func)
    end
    
    # Compute Hartree potential from the current density
    hartree_potential = compute_hartree_potential(system.density, system.basis)
    system.potential.hartree .= hartree_potential
    
    # Compute XC energy and potential (LDA or PBE)
    xc_energy, xc_potential = compute_xc(system)
    system.potential.exchange .= xc_potential
    system.potential.correlation .= 0.0
    
    # Effective potential (external is set by the caller, e.g. the
    # ionic pseudopotential once available)
    v_eff = system.potential.hartree .+ system.potential.exchange .+
            system.potential.external
    
    if !is_gamma_only(system)
        # K-point branch: one eigenproblem per k-point, common Fermi
        # level over the weighted eigenvalue set, density and band
        # energies accumulated with the zone weights.
        solution = solve_kohn_sham_kpoints(system, v_eff, system.kpoints;
                                           v_nl_ks=v_nl_ks, nlo_ks=nlo_ks,
                                           n_electrons=n_electrons,
                                           eigensolver=eigensolver,
                                           coeff_guesses=K_COEFF_CACHE[],
                                           device=RESOLVED_DEVICE[])
        K_COEFF_CACHE[] = solution.coefficients
        
        # Assemble energy components
        system.energies.kinetic = solution.kinetic_energy
        system.energies.hartree = compute_hartree_energy(system.density.data,
                                                          hartree_potential,
                                                          volume)
        system.energies.exchange = xc_energy
        system.energies.correlation = 0.0
        n_grid = length(system.density.data)
        system.energies.external =
            sum(system.density.data .* system.potential.external) *
            (volume / n_grid) + solution.nonlocal_energy
        
        # Total energy
        system.energies.total = system.energies.kinetic +
                                system.energies.hartree +
                                system.energies.exchange +
                                system.energies.correlation +
                                system.energies.external +
                                system.energies.ion_ion
        
        return system.energies.total, solution.density
    end
    
    # Solve the Kohn-Sham eigenproblem. For the iterative solver the
    # coefficient matrix of the previous iteration is the initial guess.
    coeff_guess = system.states === nothing ? nothing :
                  system.states.coefficients
    solution = solve_kohn_sham(system, v_eff, v_nl;
                               n_electrons=n_electrons,
                               eigensolver=eigensolver,
                               nlo=nlo,
                               coeff_guess=coeff_guess,
                               device=RESOLVED_DEVICE[])
    
    # Store the Kohn-Sham states for atomic systems
    if system.states !== nothing
        store_states!(system.states, solution)
    end
    
    # Assemble energy components
    system.energies.kinetic = solution.kinetic_energy
    system.energies.hartree = compute_hartree_energy(system.density.data, hartree_potential, volume)
    system.energies.exchange = xc_energy
    system.energies.correlation = 0.0
    n_grid = length(system.density.data)
    system.energies.external = sum(system.density.data .* system.potential.external) *
                                (volume / n_grid) + solution.nonlocal_energy
    
    # Total energy
    system.energies.total = system.energies.kinetic + system.energies.hartree +
                            system.energies.exchange + system.energies.correlation +
                            system.energies.external + system.energies.ion_ion
    
    return system.energies.total, solution.density
end

"""
    Run the self-consistent field calculation.
    
    Args:
    - system: DFTSystem
    - params: SCFParameters
    
    Returns:
    - system: Updated DFTSystem with converged density and energy
"""
function run_scf!(system::DFTSystem, params::SCFParameters)
    # Resolve the execution device and report it. BLAS and FFTW thread
    # pools are aligned with the Julia thread count. The GPU executes
    # the matrix-free eigensolver (dense is CPU-only).
    configure_threads!(Threads.nthreads())
    device = params.device
    if device == "auto"
        device = gpu_hook(nothing) === nothing ? "cpu" : "gpu"
    elseif device == "gpu" && gpu_hook(nothing) === nothing
        @warn "Device GPU requested but no functional CUDA device is " *
              "available; running on CPU"
        device = "cpu"
    end
    eigensolver = params.eigensolver
    if device == "gpu" && eigensolver == "dense"
        @warn "Dense eigensolver is CPU-only; using LOBPCG on the GPU"
        eigensolver = "lobpcg"
    end
    RESOLVED_DEVICE[] = device
    RESOLVED_EIGENSOLVER[] = eigensolver
    K_COEFF_CACHE[] = nothing
    CACHED_EXTERNAL[] = false
    CACHED_NLO[] = nothing
    CACHED_V_NL[] = nothing
    CACHED_NLO_KS[] = nothing
    CACHED_V_NL_KS[] = nothing
    pulay_reset!()
    println("Backend: ", backend_key())
    println("K-points: ", length(system.kpoints),
            length(system.kpoints) == 1 ? " (Gamma only)" : "")
    
    # Ion-ion (Ewald) energy is static: compute it once. For jellium it
    # stays zero (the uniform background is already part of the model).
    system.energies.ion_ion = ion_ion_energy(system;
                                            functional=pp_functional(system))
    
    # The ionic external potential and the nonlocal operators are
    # density-independent: build them once, outside the SCF loop.
    build_invariants!(system, eigensolver)
    
    # Initialize density
    initialize_uniform_density(system)
    
    # Store old density for mixing
    old_density = copy(system.density.data)
    old_energy = 0.0
    
    # Print SCF header
    println("
***  SCF Iterations")
    println()
    println(" iSCF   Total Energy (Ha)    Energy Diff (Ha)    Density Diff")
    println("-"^78)
    
    # SCF loop
    for iteration in 1:params.max_iter
        LAST_SCF_ITERATIONS[] = iteration
        # Store current density and energy
        old_density .= system.density.data
        old_energy = system.energies.total
        
        # Run SCF iteration
        new_energy, new_density = scf_iteration!(system, params)
        
        # Update density with mixing (Pulay keeps its own history,
        # the others are memoryless)
        if lowercase(params.mixing_type) == "pulay"
            system.density.data .= pulay_mixing(new_density, old_density,
                                                params.mixing_parameter)
        else
            system.density.data .= apply_mixing(new_density, old_density, params)
        end
        system.energies.total = new_energy
        
        # Calculate differences for output
        energy_diff = abs(system.energies.total - old_energy)
        density_diff = maximum(abs.(system.density.data - old_density))
        
        # Print iteration info
        iter_pad = lpad(string(iteration), 5)
        energy_pad = lpad(string(round(system.energies.total; digits=10)), 18)
        ediff_pad = lpad(string(round(energy_diff; digits=2)), 18)
        ddiff_pad = lpad(string(round(density_diff; digits=2)), 14)
        println("    ", iter_pad, "   ", energy_pad, "   ", ediff_pad, "   ", ddiff_pad)
        # Check convergence
        if check_convergence(system, params, old_energy, old_density)
            println()
            println("SCF converged in " * string(iteration) * " iterations")
            break
        end
    end
    
    return system
end

"""
    Self-consistent field calculation (non-mutating version).
    
    Args:
    - system: DFTSystem
    - params: SCFParameters
    
    Returns:
    - converged_system: New DFTSystem with converged results
"""
function self_consistent_field(system::DFTSystem, params::SCFParameters)
    # Create a copy of the system
    converged_system = deepcopy(system)
    
    # Run SCF
    run_scf!(converged_system, params)
    
    return converged_system
end

end # module SelfConsistent
