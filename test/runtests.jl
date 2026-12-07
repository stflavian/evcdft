"""
Test runner for the EVC_DFT package.

Run with the Julia test protocol:

    julia --project=@. -e 'using Pkg; Pkg.test()'

or directly:

    julia --project=@. test/runtests.jl
"""

using Test
using LinearAlgebra
using FFTW

using EVC_DFT
using EVC_DFT.Constants
using EVC_DFT.Types
using EVC_DFT.PlaneWave
using EVC_DFT.XCFunctionals
using EVC_DFT.SelfConsistent
using EVC_DFT.HSDParser
using EVC_DFT.InputParser
using EVC_DFT.Units

@testset "EVC_DFT" begin
    include("unit_tests.jl")
    include("integration_tests.jl")
    include("test_input.jl")
    include("test_phase1.jl")
    include("test_phase2a.jl")
    include("test_kohn_sham.jl")
    include("test_pseudopotentials.jl")
    include("test_ewald.jl")
    include("test_pbe.jl")
    include("test_lobpcg.jl")
    include("test_execution.jl")
    include("test_kpoints.jl")
    include("test_perf_mixing.jl")
end
