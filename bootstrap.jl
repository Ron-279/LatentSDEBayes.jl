#!/usr/bin/env julia
#=
  bootstrap.jl — Run ONCE on your machine to scaffold LatentSDEBayes.jl
  
  Usage:
    cd ~/path/to/parent/dir
    julia bootstrap.jl
  
  This creates the package via PkgTemplates, then you copy in the src/ files
  from this repo (or just use this repo directly after generating Project.toml).
=#

using PkgTemplates

t = Template(;
    user = "your-github-username",   # ← CHANGE THIS
    dir  = pwd(),
    plugins = [
        License(; name = "MIT"),
        Git(; manifest = false, ssh = true),
        GitHubActions(; x86 = false),
        Documenter{GitHubActions}(),
        Tests(; project = true),
        Readme(;
            inline_badges = true,
            badge_order = DataType[GitHubActions, Documenter],
        ),
    ],
)

t("LatentSDEBayes")

println("\n✅ Package created at $(joinpath(pwd(), "LatentSDEBayes"))")
println("Now copy the src/ directory from this scaffold into the generated package.")
println("Then: cd LatentSDEBayes && julia --project -e 'using Pkg; Pkg.instantiate()'")
