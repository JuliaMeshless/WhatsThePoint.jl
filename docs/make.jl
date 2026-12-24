using WhatsThePoint
using Documenter
using DocumenterVitepress

DocMeta.setdocmeta!(WhatsThePoint, :DocTestSetup, :(using WhatsThePoint); recursive = true)

makedocs(;
    modules = [WhatsThePoint],
    authors = "Kyle Beggs",
    sitename = "WhatsThePoint.jl",
    remotes = nothing,
    format = DocumenterVitepress.MarkdownVitepress(;
        repo = "github.com/JuliaMeshless/WhatsThePoint.jl",
        devbranch = "main",
        devurl = "dev",
        build_vitepress = (!haskey(ENV, "VITEPRESS_DEV")),
    ),
    pages = [
        "Getting Started" => [
            "Quick Start" => "quickstart.md",
            "Guide" => "guide.md",
            "Migrating to 0.4" => "migration.md",
        ],
        "Manual" => [
            "Concepts" => "concepts.md",
            "Discretization" => "discretization.md",
            "Orthtree Algorithm" => "orthtree.md",
            "Boundary & Normals" => "boundary_normals.md",
            "Point-in-Volume & Orthtree" => "isinside_orthtree.md",
            "Node Repulsion" => "repel.md",
        ],
        "API Reference" => "api.md",
    ],
    clean = false,
)

DocumenterVitepress.deploydocs(;
    repo = "github.com/JuliaMeshless/WhatsThePoint.jl",
    devbranch = "main",
    push_preview = true,
)
