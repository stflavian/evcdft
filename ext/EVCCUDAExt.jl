"""
CUDA extension for EVC_DFT.

Loaded automatically when CUDA.jl is present in the environment (see
the weak dependency in Project.toml). It provides:

- gpu_hook: device detection for the Execution backend key
- to_device: host -> device transfers (the CPU fallback is the identity)
- fft3_forward / fft3_backward: CUFFT for CuArrays, matching the FFTW
  normalization convention (unnormalized forward transform)

With this extension active and a functional device, SCFParameters
(device = "gpu" or "auto") runs the matrix-free LOBPCG eigensolver
resident on the GPU: the effective potential, the G-index map, the
Kleinman-Bylander projector blocks and all LOBPCG block operations are
CuArrays, the small Rayleigh-Ritz eigensolves run on the host, and the
results return to the host after the solve. The dense LAPACK solver
and the grid assembly (density, Hartree, GGA) remain CPU paths.

Requires CUDA hardware; without a functional device the SCF falls
back to CPU with a warning.
"""

module EVCCUDAExt

using CUDA
using CUDA.CUFFT

import EVC_DFT: Execution

function Execution.gpu_hook(::Nothing)
    CUDA.functional() || return nothing
    dev = CUDA.device()
    return (name = CUDA.name(dev),
            capability = CUDA.capability(dev),
            memory = CUDA.total_memory(dev))
end

function Execution.to_device(x::AbstractArray)
    return CuArray(x)
end

Execution.to_device(x::AbstractArray{Int}) = CuArray(x)

function Execution.fft3_forward(a::CuArray{ComplexF64, 3})
    plan = CUDA.CUFFT.plan_fft(a)
    return plan * a
end

function Execution.fft3_backward(a::CuArray{ComplexF64, 3})
    plan = CUDA.CUFFT.plan_ifft(a)
    return plan * a
end

end # module
