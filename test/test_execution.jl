"""
Tests for the Execution backend module and the device/thread output key.
"""

@testset "Execution Backend" begin
    @testset "gpu_hook fallback" begin
        @test EVC_DFT.Execution.gpu_hook(nothing) === nothing
        @test EVC_DFT.Execution.gpu_hook("anything") === nothing
    end

    @testset "backend_info" begin
        info = EVC_DFT.backend_info()
        @test info.device in ("CPU", "GPU")
        @test info.description isa String
        @test info.julia_threads == Threads.nthreads()
        @test info.blas_threads >= 1
        @test info.fftw_threads >= 0
    end

    @testset "backend_key" begin
        key = EVC_DFT.backend_key()
        @test key isa String
        @test occursin(r"^(CPU|GPU) \(", key)
        if startswith(key, "CPU")
            @test occursin("Julia threads: $(Threads.nthreads())", key)
            @test occursin("BLAS threads: ", key)
            @test occursin("FFTW threads: ", key)
        end
    end

    @testset "configure_threads!" begin
        n = EVC_DFT.configure_threads!(2)
        @test n == 2
        @test LinearAlgebra.BLAS.get_num_threads() == 2
        @test FFTW.get_num_threads() == 1
        @test_throws ErrorException EVC_DFT.configure_threads!(0)
        EVC_DFT.configure_threads!(Threads.nthreads())
    end

    @testset "fft3 round trip" begin
        a = randn(ComplexF64, 6, 6, 6)
        b = EVC_DFT.Execution.fft3_backward(
            EVC_DFT.Execution.fft3_forward(a))
        @test b ≈ a atol=1e-12
    end

    @testset "to_device identity on CPU" begin
        v = randn(4, 4)
        @test EVC_DFT.Execution.to_device(v) === v
        @test EVC_DFT.Execution.to_device(3) === 3
    end

    @testset "SCFParameters device field" begin
        params = SCFParameters()
        @test params.device == "auto"
        params = SCFParameters(device="GPU")
        @test params.device == "gpu"
    end

    @testset "Device input key" begin
        hsd = """
        Geometry {
            Periodic = Yes
            LatticeVectors [Bohr] = 1 0 0 0 1 0 0 0 1
        }
        Driver = SCF {}
        Options = {
            SCF {
                Device = GPU
            }
        }
        """
        root = EVC_DFT.HSDParser.parse_hsd_string(hsd)
        config = EVC_DFT.InputParser.extract_config(root)
        params = EVC_DFT.InputParser.build_scf_parameters(config)
        @test params.device == "gpu"
        @test params.eigensolver == "dense"
    end

    @testset "GPU fallback warning on CPU" begin
        system = create_uniform_electron_gas(5.0, 2, 10.0, (8, 8, 8))
        params = SCFParameters(max_iter=5, eigensolver="lobpcg", device="gpu")
        if EVC_DFT.Execution.gpu_hook(nothing) === nothing
            result = @test_logs (:warn,) match_mode=:any begin
                self_consistent_field(system, params)
            end
            @test result.energies.total ≈ -0.454161006 atol=1e-6
        end
    end
end
