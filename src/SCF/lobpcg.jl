"""
LOBPCG eigensolver (locally optimal block preconditioned conjugate
gradient, Knyazev, SIAM J. Numer. Anal. 38, 318 (2001)).

Solves the lowest m eigenpairs of a Hermitian eigenproblem A x = lambda x
from matrix-free applications of A, which is what large plane-wave bases
require: the dense Hamiltonian of build_hamiltonian costs O(n_g^2)
applications and an O(n_g^3) diagonalization, while LOBPCG needs only a
small multiple of m applications per iteration and never forms the
matrix.

The iteration works on the block subspace [X, W, P], where X holds the
current Ritz vectors, W the preconditioned residuals and P the previous
block of search directions. Each iteration performs a Rayleigh-Ritz
solve on the (at most) 3m-dimensional subspace and updates X and P from
the leading Ritz vectors. Only the new subspace directions (W and P)
require applications of A.

The operator and the preconditioner are passed as closures:

    apply_A!(Y, X)          # Y := A * X  (X, Y are n x k matrices)
    precondition!(W, R, l)  # W := T(R, l), per-column eigenvalue l

Both must not alias their inputs. The preconditioner only affects
convergence speed, never the result.
"""

module LOBPCG

using LinearAlgebra
using ..Execution: to_device

export lobpcg

"""
    In-place modified Gram-Schmidt orthonormalization of columns
    start:size(X, 2) against all preceding columns (two passes for
    stability). A column that becomes numerically dependent is replaced
    by a random vector, orthogonalized against the previous ones.
"""
function mgs!(X::Matrix{ComplexF64}, start::Int=1)
    for j in start:size(X, 2)
        for _ in 1:2
            for i in 1:j-1
                X[:, j] .-= X[:, i] .* dot(X[:, i], X[:, j])
            end
        end
        if norm(X[:, j]) < 1e-10
            n = size(X, 1)
            X[:, j] .= exp.(2π * im .* (1:n) ./ (n + j))
            for i in 1:j-1
                X[:, j] .-= X[:, i] .* dot(X[:, i], X[:, j])
            end
        end
        X[:, j] ./= norm(X[:, j])
    end
    return X
end

"""
    Orthonormalize the columns m+1:size(S, 2) of S against the leading
    block S[:, 1:m] and each other, in place.

    Uses two passes of Cholesky-QR: the trailing block is projected
    against the leading block and itself orthonormalized through the
    upper Cholesky factor of its Gram matrix, so all heavy work runs
    as GEMMs (BLAS on CPU, cuBLAS on GPU). A rank-deficient block
    makes the Cholesky factorization fail; the column-by-column
    modified Gram-Schmidt with dependent-column replacement is the
    fallback in that case.
"""
function orthonormalize_block!(S::AbstractMatrix{ComplexF64}, m::Int)
    nsub = size(S, 2)
    m < nsub || return S
    Xb = view(S, :, 1:m)
    B = view(S, :, m+1:nsub)
    for _ in 1:2
        B .-= Xb * (Xb' * B)
        G = Array(B' * B)
        G = (G + G') ./ 2
        try
            R = cholesky(Hermitian(G)).U
            Rinv = B isa Array ? inv(R) : to_device(inv(R))
            B .= B * Rinv
        catch
            for j in (m + 1):nsub
                for _ in 1:2
                    for i in 1:j-1
                        S[:, j] .-= S[:, i] .* dot(S[:, i], S[:, j])
                    end
                end
                nrm = norm(S[:, j])
                if nrm > 1e-10
                    S[:, j] ./= nrm
                else
                    n = size(S, 1)
                    S[:, j] .= exp.(2π * im .* (1:n) ./ (n + j))
                    for i in 1:j-1
                        S[:, j] .-= S[:, i] .* dot(S[:, i], S[:, j])
                    end
                    S[:, j] ./= norm(S[:, j])
                end
            end
            return S
        end
    end
    return S
end

"""
    Solve for the lowest m eigenpairs of a Hermitian operator.

    Args:
    - apply_A!: in-place operator application Y := A X on n x k blocks
    - n: dimension of the operator
    - m: number of eigenpairs (block size)
    - precond: in-place block preconditioner (optional)
    - X0: initial guess, n x m (optional; must have full rank)
    - tol: relative residual convergence tolerance per band
    - maxiter: maximum number of block iterations
    - verbose: print per-iteration residuals

    Returns (eigenvalues, eigenvectors, info) with info a NamedTuple
    (converged, iterations, n_applies) where n_applies counts single
    operator applications (columns).
"""
function lobpcg(apply_A!::Function, n::Int, m::Int;
                precond::Union{Nothing, Function}=nothing,
                X0::Union{Nothing, Matrix{ComplexF64}}=nothing,
                tol::Float64=1e-8, maxiter::Int=200,
                verbose::Bool=false)
    m <= n || error("LOBPCG: block size $m exceeds dimension $n")

    n_applies = 0
    apply!(Y, X) = (apply_A!(Y, X); n_applies += size(X, 2); Y)

    X = X0 === nothing ?
        to_device(Matrix{ComplexF64}(I, n, m)) :
        copy(X0)
    size(X) == (n, m) || error("LOBPCG: initial guess has size $(size(X))")
    mgs!(X)

    AX = similar(X)
    apply!(AX, X)

    # Current search directions and their images (empty in iteration 1)
    P = similar(X, n, 0)
    AP = similar(X, n, 0)

    eigenvalues = zeros(Float64, m)
    W = similar(X)
    converged = false
    iteration = 0
    iterations_done = 0

    while true
        iteration += 1
        iteration > maxiter && break
        iterations_done = iteration
        # Rayleigh quotients (X is orthonormal)
        @inbounds for i in 1:m
            eigenvalues[i] = real(dot(X[:, i], AX[:, i]))
        end

        # Residuals R = A X - X Lambda and convergence check
        R = AX .- X .* permutedims(ComplexF64.(eigenvalues))
        rmax = 0.0
        for i in 1:m
            ri = norm(R[:, i]) / max(abs(eigenvalues[i]), 1.0)
            rmax = max(rmax, ri)
        end
        verbose && println("LOBPCG iter $iteration: max rel residual ",
                           round(rmax, sigdigits=3))
        if rmax <= tol
            converged = true
            break
        end

        # Preconditioned residuals, orthogonal to X
        if precond === nothing
            W .= R
        else
            precond(W, R, eigenvalues)
        end
        W .-= X * (X' * W)
        mgs!(W)

        # Subspace [X W P] (X is orthonormal; W was orthogonalized
        # against X above; P is orthogonal to the previous X only, so
        # all appended columns are re-orthogonalized here)
        nsub = m + m + size(P, 2)
        S = hcat(X, W, P)
        orthonormalize_block!(S, m)

        # Images of the new directions only (A X is already in AS[:, 1:m])
        AS = hcat(AX, W, AP)
        AS[:, m+1:nsub] .= 0
        apply!(view(AS, :, m+1:nsub), view(S, :, m+1:nsub))

        # Rayleigh-Ritz on the subspace. The projected matrix is small
        # (<= 3m); its eigensolve runs on the host and the Ritz vectors
        # return to the device afterwards.
        Hsmall = S' * AS
        Hsmall = (Hsmall + Hsmall') ./ 2
        λs, V = eigen(Hermitian(Array(Hsmall)))
        V = X isa Array ? V : to_device(V)

        # Update the block from the leading Ritz vectors
        X = S * V[:, 1:m]
        AX = AS * V[:, 1:m]
        eigenvalues = real.(λs[1:m])

        # Next search directions: the following Ritz vectors
        if iteration < maxiter
            P = S * V[:, m+1:min(2m, nsub)]
            AP = AS * V[:, m+1:min(2m, nsub)]
        end
    end

    return eigenvalues, X,
           (converged=converged, iterations=iterations_done,
            n_applies=n_applies)
end

end # module LOBPCG
