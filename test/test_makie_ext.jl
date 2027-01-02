# SPDX-FileCopyrightText: 2025 Jelle Poland, Bart van de Lint, Uwe Fechner
# SPDX-License-Identifier: MPL-2.0

import MakieControlPlots
import MakieControlPlots.CairoMakie

@testset "Plots load with MakieControlPlots and render" begin
    @test Base.get_extension(V3Kite, :V3KiteMakieExt) !== nothing
    CairoMakie.activate!(; px_per_unit=1)
    points = [(0.0, -1.0, 0.0), (0.0, 0.0, 0.5), (0.0, 1.0, 0.0)]
    fig = plot_photogrammetry(points, [("LE", [1, 2, 3])]; figsize=(200, 150))
    image = CairoMakie.colorbuffer(fig)
    @test size(image) == (150, 200)
    @test length(unique(image)) > 1
end
