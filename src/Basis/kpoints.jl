"""
Brillouin-zone k-point grids for plane-wave DFT.

Provides Monkhorst-Pack grids (Monkhorst and Pack, PRB 13, 5188 (1976))
and Gamma-centered grids. No point-group symmetry reduction is applied:
the grid holds every point with its proper weight, so results are
exact for the requested sampling at a modest cost. Each KPoint carries
its own plane-wave set (see Types.KPoint), built from the same lattice,
cutoff and FFT grid as the Gamma basis.
"""

module KPoints

using ..Types: Lattice, KPoint, PlaneWaveBasis

export gamma_kpoint, monkhorst_pack, kpoint_grid, is_gamma

"""
    The Gamma point of a basis with weight 1 (default of every system).
"""
function gamma_kpoint(basis::PlaneWaveBasis)::KPoint
    return KPoint(zeros(3), 1.0, basis.lattice, basis.cutoff, basis.fft_size)
end

"""
    True when the k-point is the Gamma point.
"""
function is_gamma(k::KPoint)::Bool
    return all(iszero, k.coordinate)
end

"""
    Monkhorst-Pack grid over the Brillouin zone.

    The sampling is (n1, n2, n3) divisions along the three reciprocal
    lattice directions with equal weights 1/(n1*n2*n3). With
    centered=false (default) the points follow the original
    Monkhorst-Pack placement k_i = (2i - n - 1)/(2n), which avoids the
    Gamma point for even n; with centered=true the grid includes Gamma
    with k_i = (i-1)/n. A single division in a direction reduces to
    Gamma in that direction.

    Args:
    - grid: Number of divisions (n1, n2, n3)
    - basis: Plane-wave basis (lattice, cutoff, FFT grid)

    Returns:
    - Vector of KPoints covering the full Brillouin zone
"""
function monkhorst_pack(grid::Tuple{Int, Int, Int}, basis::PlaneWaveBasis;
                        centered::Bool=false)::Vector{KPoint}
    all(g -> g >= 1, grid) || error("K-point grid divisions must be positive")
    n_total = prod(grid)
    kpoints = Vector{KPoint}()
    for i in 1:grid[1]
        kx = centered ? (i - 1) / grid[1] : (2i - grid[1] - 1) / (2 * grid[1])
        for j in 1:grid[2]
            ky = centered ? (j - 1) / grid[2] : (2j - grid[2] - 1) / (2 * grid[2])
            for k in 1:grid[3]
                kz = centered ? (k - 1) / grid[3] : (2k - grid[3] - 1) / (2 * grid[3])
                push!(kpoints, KPoint([kx, ky, kz], 1.0 / n_total,
                                      basis.lattice, basis.cutoff,
                                      basis.fft_size))
            end
        end
    end
    return kpoints
end

"""
    K-point grid from a mode string: "MP" (Monkhorst-Pack, default) or
    "Gamma" (Gamma-centered).
"""
function kpoint_grid(grid::Tuple{Int, Int, Int}, basis::PlaneWaveBasis,
                     mode::String)::Vector{KPoint}
    m = lowercase(mode)
    m in ("mp", "monkhorst-pack", "monkhorstpack") && return monkhorst_pack(grid, basis)
    m in ("gamma", "centered") && return monkhorst_pack(grid, basis; centered=true)
    error("Unknown k-point mode: $mode (supported: MP, Gamma)")
end

end # module KPoints
