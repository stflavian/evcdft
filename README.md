# Experimental Vibe Code Density Functional Theory

> [!CAUTION]
> This repository is a testing ground for the current capabilities of large language
> models in the field of computational material science and computational chemistry. 
> The code here is almost entirely written by Mistral's Vibe Code, using Mistral 
> Medium 3.5, with minimal intervention from my side. The purpose of the project is 
> not to create a working product, nor to learn about Density Functional Theory, but
> to find the gaps in the knowledge of these models, and to see what can be automated 
> and what can't. Intervention from my side only happens when the model struggles so 
> much with something that the project can no longer advance. The code is currently
> only evaluated using the tests written by Vibe Code, and thus might not be safe to 
> run. BEWARE!

A modular, extensible DFT calculator implemented in Julia, following the input
conventions of DFTB+. It currently performs self-consistent plane-wave LDA and
GGA (PBE) calculations for two classes of systems:

- **Uniform electron gas (jellium)** with a uniform compensating background
- **Periodic atomic systems** at the Gamma point, using GTH/HGH separable
  dual-space Gaussian pseudopotentials (the complete PADE and PBE sections
  of the CP2K database, elements H through Rn plus the actinides)

## Features

### Implemented
- **DFTB+ HSD input format**: full parser for the subset of blocks used by
  EVC_DFT (`Geometry`, `Hamiltonian`, `Options`, `Driver`), including units,
  typed arrays, matrix blocks, and `Key = ModifierKeyword { }` forms
- **Plane wave basis**: FFT-based operations with an energy cutoff and
  FFT-frequency-convention G-vectors
- **Kohn-Sham solver**: dense Hamiltonian diagonalization at Gamma, fixed
  filling or Fermi-Dirac smearing, density reconstruction from orbitals
- **GTH/HGH pseudopotentials**: local part in reciprocal space, separable
  Kleinman-Bylander projectors (l = 0, 1, 2) with real cartesian harmonics,
  nonlocal Hamiltonian matrix, valence electron counting
- **LDA exchange-correlation**: Perdew-Zunger 81 (exchange and correlation,
  potentials and energies)
- **GGA exchange-correlation (PBE)**: PBE exchange and correlation with the
  Perdew-Wang 92 uniform-gas baseline (libxc-compatible), gradients and the
  functional-derivative potential computed on the FFT grid; selects the
  GTH-PBE parameter sets automatically
- **SCF loop**: density mixing (linear or Pulay/DIIS), iteration-invariant
  quantities hoisted out of the loop, energy/density convergence criteria,
  energy decomposition printing
- **Matrix-free LOBPCG eigensolver** (Knyazev): block preconditioned CG
  with GEMM-based subspace orthonormalization, for bases far beyond the
  reach of the dense diagonalization
- **Parallel execution**: Julia-threaded band and grid kernels, aligned
  BLAS threading, and an optional CUDA GPU backend for the LOBPCG
  eigensolver (package extension; loads automatically when CUDA.jl is
  installed and a device is present)
- **Validated physics**: local pseudopotential and projector forms match the
  DFTK reference values for Si GTH-LDA to machine precision; the jellium SCF
  reproduces the exact analytic plane-wave solution; the k-point path is
  validated against the analytic k-grid jellium solution and against
  Gamma-supercell folding at machine precision

### Planned
- Forces and stress tensor
- Spin polarization, hybrid functionals, GPU/MPI parallelization

## Installation

```bash
# Clone the repository
git clone https://github.com/stflavian/evcdft.git
cd evcdft

# Instantiate the Julia environment
julia --project -e 'using Pkg; Pkg.instantiate()'
```

## Usage

### Command-Line Interface

```bash
# Run a calculation from an input file
julia --project -e 'using EVC_DFT; run_from_input("input.hsd")'

# Or use the main CLI
julia --project -e 'using EVC_DFT; main()' input.hsd

# Show help
julia --project -e 'using EVC_DFT; main()' --help
```

### Julia REPL

```julia
using EVC_DFT

# Jellium: cubic box, 2 electrons
system = create_uniform_electron_gas(5.0, 2, 10.0, (16, 16, 16))
params = SCFParameters(max_iter=50, energy_tolerance=1e-8)
result = self_consistent_field(system, params)
println("Total energy: ", result.energies.total, " Hartree")

# Atomic system: H atom in an 8 Bohr cubic box
lattice = SimpleCubic(8.0)
basis = PlaneWaveBasis(lattice, 10.0, (16, 16, 16))
coords = zeros(Float64, 1, 4)
coords[1, 1] = 1.0            # species index
coords[1, 2:4] .= 4.0         # position in Bohr
system = DFTSystem(lattice, basis, AtomicSystem(lattice, ["H"], coords))
result = self_consistent_field(system, params)
println("Lowest eigenvalue: ", result.states.eigenvalues[1], " Hartree")
```

### Using Input Files

A jellium calculation, `jellium.hsd`:

```hsd
Geometry = {
    LatticeVectors [Angstrom] {
        5.0  0.0  0.0
        0.0  5.0  0.0
        0.0  0.0  5.0
    }
    ElectronGas {
        NumElectrons = 2
    }
}

Hamiltonian = DFT {
    XCFunctional = "LDA-PZ"
}

Options = {
    EnergyCutoff [Ha] = 10.0
    FFTGrid = (16, 16, 16)
    SCF {
        MaxIter = 50
        EnergyTolerance = 1e-8
        DensityTolerance = 1e-8
        Mixing = "Linear"
        MixingParameter = 0.5
    }
}

Driver = {
    CalculationType = "Jellium"
}
```

An atomic calculation (GaAs zincblende), `atomic_gaas.hsd`:

```hsd
Geometry = {
    TypeNames = { "Ga" "As" }
    TypesAndCoordinates [Angstrom] = {
        1  0.0        0.0        0.0
        2  1.356773   1.356773   1.356773
    }
    LatticeVectors [Angstrom] = {
        2.713546  2.713546  0.0
        0.0       2.713546  2.713546
        2.713546  0.0       2.713546
    }
    Periodic = Yes
}

Hamiltonian = DFT {
    XCFunctional = "LDA-PZ"
}

Options = {
    EnergyCutoff [Ha] = 15.0
    FFTGrid = (20, 20, 20)
    SCF {
        MaxIter = 50
        EnergyTolerance = 1e-8
        DensityTolerance = 1e-8
        Mixing = "Linear"
        MixingParameter = 0.5
    }
}

Driver = {
    CalculationType = "Atomic"
}
```

Then run:
```bash
julia --project -e 'using EVC_DFT; run_from_input("jellium.hsd")'
```

## Input File Format

EVC_DFT uses a **subset of the DFTB+ HSD format**. See `examples/` for working
input files.

### Supported Blocks

| Block | Description | Required |
|-------|-------------|----------|
| `Geometry` | System specification | ✅ Yes |
| `Geometry.LatticeVectors` | Lattice vectors (3x3 matrix) | ✅ Yes (atomic and periodic jellium) |
| `Geometry.ElectronGas` | Electron count for jellium | ✅ Yes (jellium) |
| `Geometry.TypeNames` | Element symbols for atomic systems | ✅ Yes (atomic) |
| `Geometry.TypesAndCoordinates` | Species index and positions per atom | ✅ Yes (atomic) |
| `Geometry.Periodic` | Periodic boundary conditions | ❌ No (default: Yes) |
| `Hamiltonian = DFT` | Exchange-correlation functional (`"LDA-PZ"` or `"PBE"`) | ✅ Yes |
| `Options` | Calculation parameters | ❌ No (defaults are used) |
| `Options.EnergyCutoff` | Plane wave cutoff (Hartree) | ❌ No (default: 10.0) |
| `Options.FFTGrid` | FFT grid size (tuple) | ❌ No (default: (16,16,16)) |
| `Options.SCF` | SCF parameters (`Eigensolver = "Dense"` or `"LOBPCG"`, `Device = "Auto"`, `"CPU"` or `"GPU"`) | ❌ No |
| `Options.KPointsGrid` | Brillouin-zone sampling `(n1, n2, n3)` or isotropic `n` (default: Gamma only) | ❌ No |
| `Options.KPointsMode` | Grid placement: `"MP"` (Monkhorst-Pack, default) or `"Gamma"` (Gamma-centered) | ❌ No |
| `Driver` | Calculation type (`"Jellium"` or `"Atomic"`) | ❌ No |

### Supported Units

| Unit | Description | Conversion |
|------|-------------|------------|
| `[Angstrom]` | Length in Angstrom | → Bohr |
| `[Bohr]` | Length in Bohr | No conversion |
| `[Ha]` or `[Hartree]` | Energy in Hartree | No conversion |
| `[eV]` | Energy in eV | → Hartree |
| `[nm]` | Length in nanometers | → Bohr |

### Example Input Files

- `examples/jellium.hsd` - Full jellium example with all options
- `examples/minimal.hsd` - Minimal input with defaults
- `examples/jellium_angstrom.hsd` - Example with Angstrom units
- `examples/atomic_gaas.hsd` - GaAs zincblende with GTH pseudopotentials
- `examples/atomic_h_pbe.hsd` - H atom GGA-PBE calculation
- `examples/jellium_example.jl` - Programmatic jellium usage

## Execution Backends and Threading

Every run prints a backend key in the output header, e.g.

```
Backend: CPU (sapphirerapids, Julia threads: 5, BLAS threads: 5, FFTW threads: 1)
```

which states the device (GPU or CPU) and the number of threads used on
CPU. The device is selected with `Device = Auto | CPU | GPU` in the
`Options.SCF` block (or the `device` keyword of `SCFParameters`):

- **CPU (default)**: Julia threads parallelize the band and grid
  kernels, BLAS threads are aligned with the Julia thread count, and
  FFTW stays single-threaded by design (the transforms are parallelized
  across bands instead, which avoids oversubscription). Set the thread
  count before starting Julia:

```bash
julia --threads 5 --project=@. input.jl     # or: JULIA_NUM_THREADS=5 julia ...
```

- **GPU**: with CUDA.jl installed (`Pkg.add("CUDA")`) and a functional
  CUDA device, `Device = GPU` runs the LOBPCG eigensolver resident on
  the device: coefficients, the effective potential, the FFT
  transforms (CUFFT) and the Kleinman-Bylander projectors stay in
  device memory, with only the small Ritz problems solved on the host.
  The extension loads automatically; without a device the run falls
  back to CPU with a warning. The GPU path is verified at the
  load/compile level only (no CUDA hardware in CI) and should be
  considered experimental. The dense eigensolver is CPU-only.

## K-Point Sampling

Periodic systems are sampled over the Brillouin zone with Monkhorst-Pack
grids (Monkhorst and Pack, PRB 13, 5188 (1976)) or Gamma-centered grids.
Each k-point carries its own plane-wave set `|G+k|^2/2 <= Ecut` built from
the same FFT grid, the Kleinman-Bylander projectors are evaluated at the
shifted waves `G+k`, and occupations share one Fermi level over the
weighted eigenvalue set. Without `KPointsGrid` the calculation stays at
the Gamma point, bit-for-bit identical to earlier versions.

```hsd
Geometry = {
    LatticeVectors {
        5.13  5.13  0.0
        5.13  0.0   5.13
        0.0   5.13  5.13
    }
    TypeNames = Si
    TypesAndCoordinates [Bohr] =
        1  0.0   0.0   0.0
        1  1.28  1.28  1.28
}
Hamiltonian = DFT { XCFunctional = "LDA-PZ" }
Options = {
    EnergyCutoff = 10.0
    KPointsGrid = 4          # isotropic 4x4x4 grid (or a 3-tuple)
    KPointsMode = MP         # Monkhorst-Pack (default); Gamma for centered
}
```

The programmatic API is `monkhorst_pack((n1, n2, n3), basis; centered)`
(returns `KPoint`s, stored in `system.kpoints`), and the output header
reports the number of k-points. The k-point path supports both the dense
and the LOBPCG eigensolver; per-k coefficient matrices are reused as
LOBPCG initial guesses across SCF iterations.

The implementation is validated against two exact references: the
analytic plane-wave solution of the electron gas on a k-grid, and the
folding equivalence between a Gamma-point 2x2x2 supercell and the
Gamma-centered 2x2x2 grid of the small cell (total energies agree to
machine precision up to the size factor).

## Density Mixing and SCF Performance

The SCF loop rebuilds only what actually changes between iterations:
the external potential and the Kleinman-Bylander projector blocks are
constructed once per run and reused across iterations, and the band
to/grid transforms apply cached batched FFT plans (one MEASURE plan per
grid shape and direction, shared across all bands and threads) instead
of ad-hoc plans per call. Densities are reconstructed with batched
threaded transforms as well.

The density mixer is selected with `Mixing` in the `Options.SCF` block:

```hsd
Options = {
    SCF = {
        Mixing = "Pulay"     # or "Linear" (default)
        MixingParameter = 0.5
    }
}
```

`Pulay` enables Pulay/DIIS mixing: the mixer keeps a history of the
last 8 linearly mixed densities and their SCF residuals
`F(rho_in) - rho_in`, and extrapolates the next input density as the
convex combination that minimizes the residual norm (solved through a
small regularized Gram system, with a safeguard restart when the
residual grows). Pulay mixing converges in far fewer iterations than
linear mixing for typical systems (e.g. a two-atom Si cell converges
about 5x faster), reaching the same total energy; the final total is
independent of the mixer to solver tolerance. Linear mixing remains
the default for reproducibility with earlier versions.

## Project Structure

```
evc_dft/
├── Project.toml              # Julia project file
├── README.md                 # This file
├── src/
│   ├── Core/
│   │   ├── constants.jl      # Physical constants
│   │   ├── units.jl          # Unit conversions
│   │   └── types.jl          # Data structures (Lattice, DFTSystem, AtomicSystem, ...)
│   ├── Basis/
│   │   └── plane_wave.jl     # Plane wave basis, FFTs, Hartree potential
│   ├── Potential/
│   │   ├── xc_functionals.jl # LDA (Perdew-Zunger) XC functionals
│   │   ├── gga_pbe.jl      # GGA (PBE) XC functional
│   │   ├── pseudopotentials.jl # GTH/HGH pseudopotentials
│   │   └── gth_pseudopotentials.dat # CP2K GTH parameters (all elements)
│   ├── SCF/
│   │   ├── kohn_sham.jl      # Kohn-Sham solver (Hamiltonian, occupations, density)
│   │   └── self_consistent.jl # SCF loop
│   ├── IO/
│   │   ├── hsd_parser.jl    # DFTB+ HSD format parser
│   │   └── input_parser.jl  # Input file to system construction
│   ├── cli.jl                # Command-line interface
│   └── EVC_DFT.jl            # Main module
├── test/
│   ├── runtests.jl           # Test runner
│   ├── unit_tests.jl         # Constants, units, lattice, basis
│   ├── integration_tests.jl  # End-to-end jellium calculations
│   ├── test_input.jl         # HSD parser and input files
│   ├── test_phase1.jl        # Jellium SCF against analytic results
│   ├── test_phase2a.jl       # Atomic system construction and utilities
│   ├── test_kohn_sham.jl     # Kohn-Sham solver
│   ├── test_pseudopotentials.jl # GTH pseudopotentials and atomic SCF
│   └── test_pbe.jl         # PBE functional and PBE end-to-end runs
└── examples/
    ├── jellium.hsd            # Jellium example
    ├── minimal.hsd            # Minimal example
    ├── jellium_angstrom.hsd   # Angstrom units example
    ├── atomic_gaas.hsd        # GaAs example
    └── jellium_example.jl     # Programmatic example
```

## API Documentation

### Core Types

```julia
# Lattice representation (real and reciprocal vectors, volume)
Lattice(a1, a2, a3)
SimpleCubic(a)                 # Convenience constructors
FCC(a)

# Atomic system (species, positions in Bohr, pseudopotential metadata)
AtomicSystem(lattice, species_names, types_and_coords; net_charge=0, periodic=true)

# Full DFT system (lattice, basis, electron count, density, potentials, energies)
DFTSystem(lattice, basis, n_electrons)          # jellium
DFTSystem(lattice, basis, atomic_system)        # atomic

# SCF parameters (keyword constructor)
SCFParameters(; max_iter, energy_tolerance, density_tolerance,
               mixing_parameter, mixing_type)
```

### Main Functions

```julia
# Create a uniform electron gas system
create_uniform_electron_gas(a, n_electrons, cutoff, fft_size)

# Run a self-consistent field calculation
self_consistent_field(system::DFTSystem, params::SCFParameters)

# Parse and run input files (DFTB+ HSD format)
parse_input_file(filename)
run_from_input(filename)
parse_input_string(content)
run_from_input_string(content)

# Kohn-Sham solver
build_hamiltonian(basis, v_eff, v_nl=nothing)
solve_kohn_sham(system, v_eff, v_nl=nothing; n_electrons)
```

### Pseudopotentials

```julia
# Load the GTH parameter set for an element ("PADE" or "PBE")
load_gth("Si", "PADE")::GTHPseudopotential

# Local part in reciprocal space (Hartree), G = 0 returns 0
gth_vloc_G(pp, g2, volume)

# External (ionic) potential on the real-space FFT grid
build_external_potential!(system)

# Dense Kleinman-Bylander nonlocal matrix over the basis G vectors
nonlocal_matrix(system)

# Number of valence electrons under the pseudopotential description
valence_electron_count(system)
```

Bundled parameter sets: the complete PADE and PBE sections of CP2K's
`GTH_POTENTIALS` (elements H through Rn and the actinides; Fr and Ra are
absent upstream). `Geometry.TypeNames` entries must match one of these
elements. Channels up to l = 3 (f projectors, used by lanthanides and
actinides) are supported.

### Exchange-Correlation Functionals

```julia
# LDA exchange energy density (Dirac)
lda_exchange_energy(density)

# LDA correlation energy density (Perdew-Zunger 81)
lda_correlation_energy(density)

# LDA exchange-correlation potential
lda_xc_potential(density)

# PBE (uniform-gas baseline: Perdew-Wang 92 correlation)
pw92_correlation_energy(density)

# PBE energy and potential on the FFT grid of a system
compute_pbe_xc(density, basis)
```

The functional is selected through the system (`DFTSystem(...;
xc_functional="PBE")` or `XCFunctional = "PBE"` in the input file);
PBE calculations automatically use the GTH-PBE parameter sets.

## Testing

The test suite runs against analytic reference results (jellium plane-wave
solution, GTH/HGH reference values from DFTK, Poisson-equation normalization
checks) and end-to-end calculations:

```bash
julia --project=@. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

Or directly:
```bash
julia --project=@. test/runtests.jl
```

Continuous integration runs the suite on Julia 1.10 and 1.11
(`.github/workflows/ci.yml`).

## Current Limitations

- **Full Brillouin-zone grids, no symmetry reduction**: Monkhorst-Pack and
  Gamma-centered k-point grids are sampled in full (no point-group reduction),
  so large grids cost the full number of k-points; band structures along
  high-symmetry paths are not yet available
- **CPU/GPU threading**: the LOBPCG path uses Julia threads and BLAS
  threads on CPU and an optional experimental CUDA backend for the
  eigensolver (see above); grid assembly and the dense eigensolver are
  CPU-only, and there is no distributed (MPI) parallelism yet
- **Spin-unpolarized, unpolarized-baseline PBE**: no spin polarization;
  meta-GGA and hybrid functionals are not available

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/name`)
3. Commit your changes (`git commit -am 'Add some feature'`)
4. Push to the branch (`git push origin feature/name`)
5. Open a Pull Request

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- Inspired by Quantum ESPRESSO, VASP, and DFTB+
- GTH/HGH pseudopotential parameters from the CP2K `GTH_POTENTIALS` database
  (Goedecker-Teter-Hutter, PRB 54, 1703 (1996); Hartwigsen-Goedecker-Hutter,
  PRB 58, 3641 (1998))
- Reference values for validation cross-checked against the DFTK.jl test suite
- Built with Julia for performance and productivity
- Uses FFTW.jl for efficient FFT operations

## Contact

For questions or issues, please open a GitHub issue.
