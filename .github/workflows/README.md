# GitHub Actions Workflows for EVC_DFT

## `ci.yml` - CI

**Trigger**: Push or pull request to `main`

**Purpose**: Runs the package test suite via the standard Julia test
protocol (`Pkg.test()`) on Julia 1.10 and 1.11 (Ubuntu).

**Usage**: Runs automatically on every push and pull request to `main`.
To run locally:

```bash
julia --project=@. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```
