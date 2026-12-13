# Copyright (c) 2026 Bart van de Lint
# SPDX-License-Identifier: MPL-2.0

using Test
using LinearAlgebra
using V3Kite
using SymbolicAWEModels: SymbolicAWEModels, KiteGeometry, membrane_faces

"""The particle V3's kite settings with the canopy `canopy`."""
function v3_kite_set(canopy)
    kite_set = V3KiteConfig("kite_settings_psm.yaml"; data_path = v3_data_path())
    kite_set.canopy = canopy
    return kite_set
end

"""The particle V3's structure with the canopy `canopy`."""
function v3_structure(canopy)
    data_path = v3_data_path()
    kite_set = v3_kite_set(canopy)
    set = Settings(project_path("system_psm.yaml"; data_path))
    sys, _ = V3Kite.load_v3_authoring(struc_geometry_path("system_psm.yaml"; data_path),
                                      kite_set; set)
    return sys
end

"""The stiffness of each segment of `sys` [N]."""
segment_stiffness(sys) =
    [KiteGeometry.unit_stiffness(segment, sys.materials) for segment in sys.segments]

"""The segment of `sys` between points `i` and `j`."""
segment_between(sys, i, j) =
    only(idx for (idx, segment) in enumerate(sys.segments)
         if Set(segment.points) == Set((i, j)))

"""
    resting_v3(canopy) -> SymbolicAWEModel

The particle V3 with the canopy `canopy` on a braked 150 m tether in a 10 m/s wind,
initialized.
"""
function resting_v3(canopy)
    data_path = v3_data_path()
    settings = Settings(project_path("system_psm.yaml"; data_path))
    settings.l_tether = 150.0
    sam = create_v3_model("system_psm.yaml"; data_path, settings,
                          kite_set = v3_kite_set(canopy))
    sam.set.wind_vec = [10.0, 0.0, 0.0]
    V3Kite.with_model_cache(V3Kite.default_cache_path(data_path)) do
        init!(sam; remake = false, remake_vsm = true)
    end
    set_run_value!(sam, :winches, 1, :brake, true)
    return sam
end

"""The wing points of `sam` in its wing's frame, one column per point."""
wing_shape(sam) =
    reduce(hcat, [SymbolicAWEModels.point_position_b(sam, 1, point)
                  for point in SymbolicAWEModels.wing_points(sam, 1)])

"""`sam` flown for `duration` [s] at its pose; whether every step succeeded."""
fly!(sam, duration; dt = 0.05) =
    all(sim_step!(sam; set_values = [0.0], dt, vsm_interval = 5)
        for _ in 1:round(Int, duration / dt))

@testset "membrane canopy" begin
    spring_net = v3_structure(:spring_net)
    membrane = v3_structure(:membrane)
    quads = [face.points for face in spring_net.canopy_faces]
    diagonals = Set(Iterators.flatten(
        (segment_between(spring_net, le_i, te_j), segment_between(spring_net, te_i, le_j))
        for (le_i, te_i, te_j, le_j) in quads))

    @testset "the canopy is spring_net or membrane" begin
        @test parse_canopy("Membrane") === :membrane
        @test_throws ErrorException parse_canopy("membranes")
    end

    @testset "the spring-net V3 has no membranes" begin
        @test isempty(membrane_faces(spring_net))
        @test all(>(0), segment_stiffness(spring_net)[collect(diagonals)])
    end

    @testset "each canopy bay is split along both diagonals, at half the fabric" begin
        faces = [membrane.canopy_faces[face] for face in membrane_faces(membrane)]
        @test all(face.model.thickness ≈ 1.232e-4 / 2 for face in faces)
        for (le_i, te_i, te_j, le_j) in quads
            in_bay = [Set(face.points) for face in faces
                      if issubset(face.points, (le_i, te_i, te_j, le_j))]
            @test length(in_bay) == 4
            @test count(corners -> issubset((le_i, te_j), corners), in_bay) == 2
            @test count(corners -> issubset((te_i, le_j), corners), in_bay) == 2
        end
    end

    @testset "only the bays' diagonal springs go slack" begin
        before, after = segment_stiffness(spring_net), segment_stiffness(membrane)
        @test all(iszero, after[collect(diagonals)])
        kept = setdiff(eachindex(before), diagonals)
        @test after[kept] == before[kept]
    end

    @testset "a membrane-canopy V3 flies and holds the spring-net V3's shape" begin
        shapes = map((:spring_net, :membrane)) do canopy
            sam = resting_v3(canopy)
            @test fly!(sam, 20.0)
            wing_shape(sam)
        end
        @test maximum(norm.(eachcol(shapes[2] .- shapes[1]))) < 0.1
    end

    @testset "a membrane-canopy V3 searches its equilibrium from where it was built" begin
        search = SymbolicAWEModels.find_equilibrium!(resting_v3(:membrane); max_rounds = 2)
        @test search.rounds == 2 && isfinite(search.residual)
    end
end
