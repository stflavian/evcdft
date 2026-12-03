"""
Unit conversion helpers for working with atomic units.

The conversion factors themselves (angstrom_to_bohr, hartree_to_ev, ...)
are constants defined in the Constants module. This module provides
convenience conversion functions that operate on scalars, vectors,
matrices, and 3D arrays.
"""

module Units

using ..Constants: angstrom_to_bohr, bohr_to_angstrom,
                   hartree_to_ev, ev_to_hartree

export to_bohr, to_angstrom, to_ev, to_hartree

"""
    Convert a length from Angstrom to Bohr.
"""
to_bohr(x::Real) = x * angstrom_to_bohr
to_bohr(v::AbstractVector) = v .* angstrom_to_bohr
to_bohr(m::AbstractMatrix) = m .* angstrom_to_bohr
to_bohr(a::AbstractArray{T,3}) where T = a .* angstrom_to_bohr

"""
    Convert a length from Bohr to Angstrom.
"""
to_angstrom(x::Real) = x * bohr_to_angstrom
to_angstrom(v::AbstractVector) = v .* bohr_to_angstrom
to_angstrom(m::AbstractMatrix) = m .* bohr_to_angstrom
to_angstrom(a::AbstractArray{T,3}) where T = a .* bohr_to_angstrom

"""
    Convert energy from Hartree to eV.
"""
to_ev(x::Real) = x * hartree_to_ev
to_ev(v::AbstractVector) = v .* hartree_to_ev
to_ev(m::AbstractMatrix) = m .* hartree_to_ev
to_ev(a::AbstractArray{T,3}) where T = a .* hartree_to_ev

"""
    Convert energy from eV to Hartree.
"""
to_hartree(x::Real) = x * ev_to_hartree
to_hartree(v::AbstractVector) = v .* ev_to_hartree
to_hartree(m::AbstractMatrix) = m .* ev_to_hartree
to_hartree(a::AbstractArray{T,3}) where T = a .* ev_to_hartree

# Type aliases for clarity
const Length = Float64  # In Bohr
const Energy = Float64  # In Hartree
const Angle = Float64   # In radians

end # module Units
