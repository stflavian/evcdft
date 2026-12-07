"""
Execution backend introspection and configuration.

Reports where the calculation runs (CPU or GPU device) and how many
threads each CPU thread pool uses, and configures them. The SCF output
carries this information as a header key.

Thread pools on CPU:
- Julia threads (Threads.nthreads): the band loops of the
  matrix-free solver and the elementwise kernels
- BLAS threads (OpenBLAS): all GEMM/`mul!` calls (LOBPCG blocks,
  Kleinman-Bylander application, the dense solver)
- FFTW threads: the grid FFTs

GPU detection goes through `gpu_hook`: the CUDA package extension
overrides it when CUDA.jl is loaded and a functional device is
available; without it, or without a device, the hook returns nothing
and the backend is CPU.
"""

module Execution

using LinearAlgebra
using FFTW

export backend_info, configure_threads!, gpu_hook, fft3_forward,
       fft3_backward, to_device, fft4_plan

"""
    Hook for GPU detection, extended by the CUDA package extension.
    Returns nothing when no functional GPU is available, and a
    NamedTuple (name, capability, memory) otherwise. The argument is
    always nothing; it exists so that the extension can add a more
    specific method without overwriting this fallback.
"""
function gpu_hook end
gpu_hook(::Any) = nothing

"""
    Number of threads FFTW currently uses (0 before the first plan).
"""
function fftw_threads()
    try
        return FFTW.get_num_threads()
    catch
        return 0
    end
end

"""
    Backend information as a NamedTuple:

    - device: "CPU" or "GPU"
    - description: CPU model or GPU device name
    - gpu: GPU name (or nothing)
    - julia_threads, blas_threads, fftw_threads: CPU thread pools

    This is the information printed in the SCF output header.
"""
function backend_info()
    gpu = gpu_hook(nothing)
    if gpu === nothing
        cpu = Sys.CPU_NAME
        return (device = "CPU",
                description = cpu,
                gpu = nothing,
                julia_threads = Threads.nthreads(),
                blas_threads = LinearAlgebra.BLAS.get_num_threads(),
                fftw_threads = fftw_threads())
    end
    return (device = "GPU",
            description = gpu.name,
            gpu = gpu.name,
            julia_threads = Threads.nthreads(),
            blas_threads = LinearAlgebra.BLAS.get_num_threads(),
            fftw_threads = fftw_threads())
end

"""
    One-line human-readable backend key for program output, e.g.

        CPU (model, Julia threads: 5, BLAS threads: 5, FFTW threads: 5)
        GPU (NVIDIA GeForce RTX 4090; CPU fallback threads: 5)
"""
function backend_key()
    info = backend_info()
    if info.device == "CPU"
        return "CPU ($(info.description), Julia threads: $(info.julia_threads), " *
               "BLAS threads: $(info.blas_threads), FFTW threads: $(info.fftw_threads))"
    end
    return "GPU ($(info.gpu); CPU fallback threads: $(info.julia_threads))"
end

"""
    Configure the CPU thread pools for the SCF: BLAS thread count is
    set to `n`. FFTW stays single-threaded on purpose: the plane-wave
    kernels parallelize across bands with Julia threads, and FFTW
    threads inside that loop oversubscribe the cores (the transforms
    are small compared to the band count). The Julia thread count
    cannot be changed after startup; it is set via `julia --threads=n`
    or JULIA_NUM_THREADS.
"""
function configure_threads!(n::Int)
    n >= 1 || error("Thread count must be positive")
    LinearAlgebra.BLAS.set_num_threads(n)
    FFTW.set_num_threads(1)
    return n
end

"""
    3D forward FFT dispatching on the array type: FFTW for CPU arrays,
    CUFFT for CuArrays (installed by the CUDA extension).
"""
function fft3_forward end

"""
    3D backward (inverse, unnormalized-convention-compatible) FFT
    dispatching on the array type.
"""
function fft3_backward end

fft3_forward(a::Array{ComplexF64, 3}) = FFTW.fft(a)
fft3_backward(a::Array{ComplexF64, 3}) = FFTW.ifft(a)

"""
    Cache of measured FFTW plans for batched 3D transforms: arrays of
    shape (nx, ny, nz, nband) transformed along the first three
    dimensions. Planning with FFTW_MEASURE is expensive, so each array
    shape is planned once and reused with mul! by the hot kernels.
"""
const FFT4_PLAN_CACHE = Dict{Tuple{Bool, NTuple{4, Int}}, Any}()
const FFT4_PLAN_LOCK = ReentrantLock()

"""
    Measured FFTW plan for a batched 3D transform of the given 4D
    array shape (forward or inverse), cached across calls.
"""
function fft4_plan(size4::NTuple{4, Int}, forward::Bool)
    key = (forward, size4)
    return lock(FFT4_PLAN_LOCK) do
        get!(FFT4_PLAN_CACHE, key) do
            buf = Array{ComplexF64}(undef, size4)
            if forward
                FFTW.plan_fft(buf, (1, 2, 3); flags=FFTW.MEASURE)
            else
                FFTW.plan_ifft(buf, (1, 2, 3); flags=FFTW.MEASURE)
            end
        end
    end
end

fft3_forward(a::Array{ComplexF64, 4}) = fft4_plan(size(a), true) * a
fft3_backward(a::Array{ComplexF64, 4}) = fft4_plan(size(a), false) * a

"""
    Transfer an array to the active compute device. On CPU this is the
    identity; the CUDA package extension overrides it to move data to
    a CuArray.
"""
function to_device end
to_device(x) = x

end # module
