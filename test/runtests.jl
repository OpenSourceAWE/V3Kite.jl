# Copyright (c) 2025 Jelle Poland, Bart van de Lint
# SPDX-License-Identifier: MPL-2.0

using Test
using LinearAlgebra
using V3Kite
using KitePodModels: KCU
using SymbolicAWEModels: quaternion_to_rotation_matrix, TUBE_SHEAR_COEFF,
    tube_linear_rigidities, membrane_linear_rigidities, AeroSpec, update_from_sysstate!

@testset "V3Kite.jl" begin

    # Runs first: wipes the shared cache scratchspace, so every other test
    # below it rebuilds from a clean cache rather than reusing a stale one.
    include("test_delete_cache_parking.jl")

    @testset "Calibration Constants" begin
        @test V3_STEERING_L0_BASE == 1.6
        @test V3_DEPOWER_L0_BASE == 0.2
        @test V3_STEERING_GAIN == 1.4
        @test V3_DEPOWER_GAIN == 5.0
    end

    @testset "Steering Conversion" begin
        # Zero steering — base values
        L_left, L_right =
            steering_percentage_to_lengths(0.0)
        @test L_left ≈ V3_STEERING_L0_BASE
        @test L_right ≈ V3_STEERING_L0_BASE

        # Full positive: left tape shorter, right tape longer
        L_left, L_right =
            steering_percentage_to_lengths(100.0)
        @test L_left < L_right
        @test L_left ≈ V3_STEERING_L0_BASE - V3_STEERING_GAIN
        @test L_right ≈ V3_STEERING_L0_BASE + V3_STEERING_GAIN

        # Full negative: right tape shorter, left tape longer
        L_left, L_right =
            steering_percentage_to_lengths(-100.0)
        @test L_right < L_left
        @test L_left ≈ V3_STEERING_L0_BASE + V3_STEERING_GAIN
        @test L_right ≈ V3_STEERING_L0_BASE - V3_STEERING_GAIN

        # Symmetry
        L_left_neg, L_right_neg =
            steering_percentage_to_lengths(-50.0)
        L_left_pos, L_right_pos =
            steering_percentage_to_lengths(50.0)
        @test L_left_neg ≈ L_right_pos
        @test L_right_neg ≈ L_left_pos
    end

    @testset "Steering Round-Trip" begin
        for pct in [-100.0, -50.0, -25.0, 0.0,
                     25.0, 50.0, 100.0]
            L_left, L_right =
                steering_percentage_to_lengths(pct)
            pct_recovered =
                steering_length_to_percentage(
                    L_left, L_right)
            @test pct_recovered ≈ pct
        end
    end

    @testset "Depower Conversion" begin
        L_depower = depower_percentage_to_length(0.0)
        @test L_depower ≈ V3_DEPOWER_L0_BASE

        L_depower = depower_percentage_to_length(100.0)
        @test L_depower ≈ V3_DEPOWER_L0_BASE + V3_DEPOWER_GAIN

        L_depower = depower_percentage_to_length(50.0)
        @test L_depower ≈ V3_DEPOWER_L0_BASE +
            V3_DEPOWER_GAIN / 2
    end

    @testset "Depower Round-Trip" begin
        for pct in [0.0, 25.0, 50.0, 75.0, 100.0]
            L_depower = depower_percentage_to_length(pct)
            pct_recovered =
                depower_length_to_percentage(L_depower)
            @test pct_recovered ≈ pct
        end
    end

    @testset "Custom l0_base Parameter" begin
        custom_base = V3_STEERING_L0_BASE - 0.2
        L_left, L_right = steering_percentage_to_lengths(
            0.0; l0_base=custom_base)
        @test L_left ≈ custom_base
        @test L_right ≈ custom_base

        custom_base = V3_DEPOWER_L0_BASE - 0.2
        L_depower = depower_percentage_to_length(
            0.0; l0_base=custom_base)
        @test L_depower ≈ custom_base
    end

    @testset "Geometry Suffix" begin
        suffix = build_geom_suffix(0.0, 1.6, 1.6, 0.4, 0.95)
        @test suffix == "dp0.0_sl1.6_sr1.6_tip0.4_te0.95"

        suffix = build_geom_suffix(0.2, 1.4, 1.8, 0.5, 1.0)
        @test suffix == "dp0.2_sl1.4_sr1.8_tip0.5_te1.0"
    end

    @testset "Cache-Key Number Tag" begin
        # num_tag feeds a file name: no trailing ".0", no dots from vector separators.
        @test V3Kite.num_tag(40.0) == "40"
        @test V3Kite.num_tag(0.0) == "0"
        @test V3Kite.num_tag([0.0, 0.0, 40.0]) == "0-0-40"
        @test V3Kite.num_tag(69.5) == "69.5"
        # Distinct elevations must produce distinct tags.
        @test V3Kite.num_tag(70.0) != V3Kite.num_tag(69.5)
    end

    @testset "Short Cache Path" begin
        # Windows can't open paths of 260 characters or more
        short = joinpath("cache", "settled_dp1.45.arrow")
        @test V3Kite.short_cache_path(short) == short
        dir = joinpath("C:", "Users", "someone", ".julia", "scratchspaces", "v3kite_cache")
        long1 = joinpath(dir, "settled_" * "x"^250 * "_a.arrow")
        long2 = joinpath(dir, "settled_" * "x"^250 * "_b.arrow")
        p1 = V3Kite.short_cache_path(long1)
        @test length(p1) <= V3Kite.MAX_CACHE_PATH
        @test dirname(p1) == dir
        @test endswith(p1, ".arrow")
        @test p1 == V3Kite.short_cache_path(long1)
        @test p1 != V3Kite.short_cache_path(long2)
    end

    @testset "Settled Cache Aero Mode" begin
        # An aero mode reaches the settled geometry through the wing's aero
        # object, so it has to reach the cache name too. A short `cache_path`
        # keeps `short_cache_path` from hashing the tags away.
        init_row = (x=100.0, y=0.0, z=180.0, vx=0.0, vy=0.0, vz=0.0,
                    heading=0.0, steering=0.0, depower=0.25,
                    wind_vec=[10.0, 0.0, 0.0])
        cfg_dir = V3Kite.V3SettleConfig()
        cfg_cont = V3Kite.V3SettleConfig(kite_set=V3KiteConfig(
            aero_mode=V3Kite.SymbolicAWEModels.ContinuousAero()))
        path_dir = V3Kite.settled_state_path(cfg_dir, init_row; cache_path="c")
        path_cont = V3Kite.settled_state_path(cfg_cont, init_row; cache_path="c")
        @test path_dir != path_cont
        @test occursin("_aeroContinuousAero", path_cont)
        @test !occursin("_aero", path_dir)
        @test endswith(path_dir, ".arrow")

        # A state logged for one geometry has the wrong point count for another.
        cfg_beam = V3Kite.V3SettleConfig(project="system_beam.yaml")
        path_beam = V3Kite.settled_state_path(cfg_beam, init_row; cache_path="c")
        @test path_beam != path_dir
        @test occursin("_struc_geometry_beam", path_beam)

        # The depower offset lengthens the depower tape settling flies.
        offset_path(offset) = V3Kite.settled_state_path(V3Kite.V3SettleConfig(
            kite_set=V3KiteConfig(geom=V3Kite.V3GeomAdjustConfig(depower_offset=offset))),
            init_row; cache_path="c")
        @test offset_path(-0.1) != offset_path(0.0)
        # Wing mass and drag change the equilibrium the wing settles into.
        cfg_loaded = V3Kite.V3SettleConfig(kite_set=V3KiteConfig(
            wing_mass=11.0, wing_drag_coeff=0.07))
        path_loaded = V3Kite.settled_state_path(cfg_loaded, init_row; cache_path="c")
        @test occursin("_wm11-0.75_wcd0.07", path_loaded)
        @test !occursin("_wm", path_dir) && !occursin("_wcd", path_dir)
    end

    @testset "Replay log name holds the depower as flown" begin
        replay_name(offset) = build_replay_name("ekf_awe_2025-10-09.h5", "15:36:29.0",
            "15:36:38.0", 39.37, 2.04, V3Kite.V3GeomAdjustConfig(depower_offset=offset))
        @test replay_name(-0.10) != replay_name(-0.07)
    end

    @testset "Default Cache Path" begin
        # Every install mode — Pkg-installed or a development checkout — caches
        # to the same scratchspace, regardless of the `data_path` argument, so
        # `precompile.jl`'s warm-up artifacts and every runtime caller agree on
        # where to look.
        dev = v3_data_path()
        foreign = mktempdir()
        redirected = V3Kite.default_cache_path(dev)
        @test redirected != dev
        @test !startswith(redirected, joinpath(DEPOT_PATH[1], "packages"))
        @test occursin("scratchspaces", redirected)
        @test V3Kite.default_cache_path(foreign) == redirected
    end

    @testset "V3GeomAdjustConfig Defaults" begin
        gc = V3GeomAdjustConfig()
        @test gc.reduce_steering == false
        @test gc.steering_reduction == 0.2
        @test gc.reduce_depower == false
        @test gc.depower_reduction == 0.2
    end

    @testset "Coordinate Utilities" begin
        @test wrap_to_pi(0.0) ≈ 0.0
        @test wrap_to_pi(π) ≈ -π atol=1e-10
        @test wrap_to_pi(-π) ≈ -π atol=1e-10
        @test wrap_to_pi(2π) ≈ 0.0 atol=1e-10
        @test wrap_to_pi(3π) ≈ -π atol=1e-10
        @test wrap_to_pi(-3π) ≈ -π atol=1e-10
    end

    @testset "V3 Data Path" begin
        path = v3_data_path()
        @test isdir(path)
    end

    @testset "Project Settings Files" begin
        # Every project file has to name what a run needs, and every settings
        # file it names has to parse into its struct: a key renamed on one side
        # only surfaces here rather than mid-run.
        set_data_path(v3_data_path())
        for project in ("system_reelout.yaml",
                        "system_cabauw.yaml", "system_psm.yaml",
                        "system_beam.yaml", "system_psm_replay.yaml",
                        "system_beam_replay.yaml")
            kite_set = load_kite(project)
            @test kite_set isa V3KiteConfig
            @test kite_set.init_mode in (:settle, :relaxed_state)
            @test isfile(struc_geometry_path(project))
            settle = load_settle(project; kite_set)
            @test settle.project == project
            @test settle.num_steps > 0
        end

        # The beam is flown from a state relaxed at one depower, so the
        # project's depower is not free to disagree with it.
        beam_set = Settings("system_beam.yaml")
        @test occursin("dp$(Int(beam_set.depower))",
            load_kite("system_beam.yaml").init_state)

        beam = load_kite("system_beam.yaml")
        @test beam.backend isa KernelBackend
        @test !beam.geom.reduce_tip && !beam.geom.reduce_te
        @test beam.bridle.compression_frac == 0.0
        @test beam.init_mode == :settle
        @test beam.aero_mode isa AeroSpec{AeroPressure}

        # The settling schedule sets the transient, the kite file what flies.
        beam_settle = load_settle("system_beam.yaml"; kite_set=beam)
        @test beam_settle.body_start_damping == [0.0, 0.0, 40.0]
        @test beam_settle.kite_set.body_sim_damping == beam.body_sim_damping

        # A beam wing's nodes are BODY_STATIC points, which the point damping
        # in every other settling schedule cannot reach.
        for project in ("system_beam.yaml", "system_beam_replay.yaml")
            settle = load_settle(project; kite_set=load_kite(project))
            @test any(!iszero, settle.beam_body_start_damping)
            @test any(!iszero, settle.beam_angular_start_damping)
        end

        # A replay settles onto a recorded row that carries a velocity, so its
        # course is defined and is what the flight it feeds starts on.
        for project in ("system_psm_replay.yaml", "system_beam_replay.yaml")
            settle = load_settle(project; kite_set=load_kite(project))
            @test settle.course_correction_mode === :course
        end

        # A node body's y axis is the in-plane span, and spanwise runs -y to
        # +y, which is VortexStepMethod's `spanwise_direction`.
        for name in ("struc_geometry_beam.yaml", "struc_geometry_beam_wing.yaml")
            table = V3Kite.YAML.load_file(
                joinpath(v3_data_path(), name))["bodies"]
            quat_col = findfirst(==("Q_b_to_w"), table["headers"])
            spanwise = count(table["data"]) do row
                quaternion_to_rotation_matrix(Float64.(row[quat_col]))[2, 2] > 0
            end
            @test spanwise == length(table["data"])
        end

        # The y_ref points are a mirror pair, so the body y axis lies along the span.
        for name in ("struc_geometry_beam.yaml", "struc_geometry_beam_wing.yaml")
            yaml = V3Kite.YAML.load_file(joinpath(v3_data_path(), name))
            points = yaml["points"]
            pos_col = findfirst(==("pos_cad"), points["headers"])
            pos = Dict(row[1] => Float64.(row[pos_col]) for row in points["data"])
            first_ref, second_ref = (pos[ref]
                for ref in only(yaml["wings"]["data"])["y_ref_points"])
            @test first_ref ≈ second_ref .* [1, -1, 1]
        end

        # The hinge is the chord receiver nearest the crease the aero tables
        # were deflected about; the other two are the chord's own ends.
        topo = V3BeamTopology()
        nodes = V3Kite.SurfplanAdapter.flap_delta_nodes(
            topo.chord_control_fractions, topo.crease_frac)
        for name in ("struc_geometry_beam.yaml", "struc_geometry_beam_wing.yaml")
            table = V3Kite.YAML.load_file(
                joinpath(v3_data_path(), name))["stations"]
            flap_col = findfirst(==("flap_points"), table["headers"])
            point_col = findfirst(==("points"), table["headers"])
            for (i, row) in enumerate(table["data"])
                @test row[flap_col] == ["wing_ctrl_$(i)_$j" for j in nodes]
                @test row[flap_col] ⊆ row[point_col]
            end
        end

        for (name, n_faces) in ("struc_geometry.yaml" => 9,
                "struc_geometry_beam.yaml" => 90, "struc_geometry_beam_wing.yaml" => 90)
            yaml = V3Kite.YAML.load_file(joinpath(v3_data_path(), name))
            stations = yaml["stations"]
            point_col = something(findfirst(==("points"), stations["headers"]),
                findfirst(==("point_idxs"), stations["headers"]))
            chords = [row[point_col] for row in stations["data"]]
            faces = [face[3] for face in yaml["canopy_faces"]["data"]]
            @test length(faces) == n_faces
            per_bay = n_faces ÷ (length(chords) - 1)
            for (i, bay) in enumerate(Iterators.partition(faces, per_bay))
                near = [first.(bay); bay[end][2]]
                far = [getindex.(bay, 4); bay[end][3]]
                @test near[[1, end]] == chords[i][1:2]
                @test far[[1, end]] == chords[i + 1][1:2]
                @test allunique(near) && near ⊆ chords[i]
                @test allunique(far) && far ⊆ chords[i + 1]
                @test getindex.(bay, 2) == near[2:end]
                @test getindex.(bay, 3) == far[2:end]
            end
        end

        # A two-station wing with one interior receiver: two cells, LE half first.
        mktempdir() do dir
            spec(i, j, frac) = (name = "wing_ctrl_$(i)_$j", pos = [frac, i - 1.0, 0.0],
                station = i, frac, tube = "strut_$i")
            tables = (n = 2, mid = 1, le_ids = [1, 3], te_ids = [2, 4],
                wing_pt = Dict(1 => "wing_le_1", 2 => "wing_te_1",
                    3 => "wing_le_2", 4 => "wing_te_2"),
                wing_body = Dict(k => "b" for k in 1:4),
                control_specs = [spec(i, j, frac)
                                 for i in 1:2 for (j, frac) in enumerate((0.0, 0.5, 1.0))],
                body_rows = [["b", 0.0, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], "DYNAMIC",
                    [1.0, 0.0, 0.0, 0.0]]],
                tube_rows = [["t", ["b"], 0.1, 0.0, "x", "y", 0.5, 0.0]],
                flap_points = [["wing_ctrl_1_1"], ["wing_ctrl_2_1"]])
            geom = (pos = Dict(1 => [0.0, 0.0, 0.0], 2 => [1.0, 0.0, 0.0],
                    3 => [0.0, 1.0, 0.0], 4 => [1.0, 1.0, 0.0]),
                wing_connections = [("te_1", 2, 4)])
            path = joinpath(dir, "wing.yaml")
            V3Kite.SurfplanAdapter.write_model(path, tables, geom, nothing,
                V3BeamTopology(); full = false)
            @test V3Kite.YAML.load_file(path)["canopy_faces"]["data"] == [
                ["canopy_1_1", 1,
                    ["wing_le_1", "wing_ctrl_1_2", "wing_ctrl_2_2", "wing_le_2"]],
                ["canopy_1_2", 1,
                    ["wing_ctrl_1_2", "wing_te_1", "wing_te_2", "wing_ctrl_2_2"]]]
        end

        # A geometry carrying polars alone cannot fly `pressure`, and says so
        # when the project loads rather than inside the model build.
        @test_throws ErrorException aero_geometry_path("system_psm.yaml";
            aero_mode=AeroPressure())

        # A typo in a settings file is caught when it loads, not silently
        # defaulted.
        @test_throws ErrorException V3Kite.fill_struct(
            V3BridleConfig, Dict("compresion_frac" => 0.5))
    end

    @testset "Project Outside The Package" begin
        # A project kept elsewhere reads its own settings files and falls back
        # to the ones V3Kite ships for what it does not carry.
        mktempdir() do dir
            cp(joinpath(v3_data_path(), "system_beam.yaml"),
               joinpath(dir, "system_beam.yaml"))
            text = read(joinpath(v3_data_path(), "kite_settings_beam.yaml"), String)
            write(joinpath(dir, "kite_settings_beam.yaml"),
                  replace(text, "wing_mass: 0.0" => "wing_mass: 3.0"))
            project = joinpath(dir, "system_beam.yaml")
            @test load_kite(project).wing_mass == 3.0
            @test dirname(struc_geometry_path(project)) == v3_data_path()
            @test project_data_path(project, nothing) == dir
            @test project_data_path("system_beam.yaml", nothing) == v3_data_path()
            @test load_kite("system_beam.yaml").wing_mass == 0.0
        end
    end

    @testset "Relaxed State Keeps The Orientation It Was Saved With" begin
        for name in ("relaxed_struc_geometry_dp20", "relaxed_struc_geometry_beam_dp20")
            path = joinpath(v3_data_path(), "$name.arrow")
            table = V3Kite.KiteUtils.Arrow.Table(path)
            saved = first.([table.Qw[1], table.Qx[1], table.Qy[1], table.Qz[1]])
            @test read_state_log(path).orient ≈ saved
        end
    end

    @testset "Wing Stations" begin
        config = V3Kite.V3SettleConfig()
        data_path = V3Kite.project_data_path(config.project, nothing)
        sys, _, _ = V3Kite.build_settling_struct(config; data_path,
            source_struc = V3Kite.struc_geometry_path(config.project; data_path),
            source_aero = V3Kite.aero_geometry_path(config.project; data_path,
                aero_mode = V3Kite.resolve_aero_mode(config.kite_set)))
        @test length(sys.spanwise_stations) == 10
        sam = SymbolicAWEModel(nothing, sys)
        @test length(run_value(sam, :wings, 1, :station_idxs)) == 10
        @test length(wing_station_chords(sam)) == 10
        span_y, twist = wing_twist_dist(sam)
        @test length(span_y) == 10
        @test length(twist) == 10
    end

    @testset "A Flight Data Row Places The Run At Its Elevation, Azimuth And Velocity" begin
        config = V3Kite.V3SettleConfig()
        data_path = V3Kite.project_data_path(config.project, nothing)
        sys, transforms, set = V3Kite.build_settling_struct(config; data_path,
            source_struc = V3Kite.struc_geometry_path(config.project; data_path),
            source_aero = V3Kite.aero_geometry_path(config.project; data_path,
                aero_mode = V3Kite.resolve_aero_mode(config.kite_set)))
        sam = SymbolicAWEModel(set, sys; transforms)
        anchor = run_value(sam, :points, transforms[1].base_point, :pos_w)
        elevation, azimuth = deg2rad(55.0), deg2rad(25.0)
        tether_length = norm(run_value(sam, :wings, 1, :pos_w) - anchor)
        wing_pos = tether_length * [cos(elevation) * cos(azimuth),
                                    -cos(elevation) * sin(azimuth), sin(elevation)]
        row = (x=wing_pos[1], y=wing_pos[2], z=wing_pos[3], vx=1.0, vy=2.0, vz=3.0,
               heading=0.4, steering=0.0, depower=0.2, wind_vec=[7.0, 0.0, 0.0])
        update_sys_struct_from_data!(sam, row)
        relative = run_value(sam, :wings, 1, :pos_w) - anchor
        @test run_value(sam, :points, transforms[1].base_point, :pos_w) ≈ anchor
        @test atan(relative[3], hypot(relative[1], relative[2])) ≈ elevation atol=1e-6
        @test atan(-relative[2], relative[1]) ≈ azimuth atol=1e-6
        @test run_value(sam, :bodies, 1, :vel_w) ≈ [1.0, 2.0, 3.0]
        @test set.wind_vec == [7.0, 0.0, 0.0]
    end

    @testset "A Relaxed State Is Laid Out Unstrained At The Tether Length Asked For" begin
        config = load_settle("system_beam_replay.yaml")
        data_path = V3Kite.project_data_path(config.project, nothing)
        state_path = project_file(config.project, config.kite_set.init_state; data_path)
        function placed_model(tether_length)
            sys, transforms, set = V3Kite.build_settling_struct(config; data_path,
                source_struc = V3Kite.struc_geometry_path(config.project; data_path),
                source_aero = project_file(config.project, "cfd_aero_geometry.yaml"; data_path))
            V3Kite.place_at_tether_length!(sys, transforms, tether_length)
            return SymbolicAWEModel(set, sys; transforms)
        end
        sam = placed_model(247.557)
        @test V3Kite.restore_state!(sam, state_path)
        @test run_value(sam, :tethers, 1, :len) ≈ 247.557
        @test run_value(sam, :tethers, 1, :stretched_len) ≈ 247.557 atol=1e-6

        # At the length it was relaxed at, the state is restored as logged.
        logged_length = first(read_state_log(state_path).l_tether)
        sam = placed_model(logged_length)
        logged = placed_model(logged_length)
        update_from_sysstate!(logged, read_state_log(state_path))
        @test V3Kite.restore_state!(sam, state_path)
        @test all(run_value(sam, :points, i, :pos_w) == run_value(logged, :points, i, :pos_w)
                  for i in eachindex(sam.definition.points))
    end

    @testset "Beam Wing Loads Its Tubes" begin
        sam = create_v3_model("system_beam.yaml")
        sys = sam.definition
        @test length(sys.tubes) == 21
        @test count(point -> !isnothing(point.tube), sys.points) == 150
        @test all(tube -> isapprox(tube.model.shear_coeff, TUBE_SHEAR_COEFF;
            atol = 1e-4), sys.tubes)
        pressure_bar = V3BeamTopology().pressure_bar
        @test all(i -> run_value(sam, :tubes, i, :EIy) ≈ tube_linear_rigidities(
            sys.tubes[i].diameter / 2, pressure_bar)[3], eachindex(sys.tubes))
    end

    @testset "Comer-Levy Bending Softens Each Beam Tube Past Wrinkling" begin
        sys, _ = load_authoring(joinpath(v3_data_path(), "struc_geometry_beam.yaml");
            name = "beam", set = Settings("system_beam.yaml"))
        torsion = [tube.GJ for tube in sys.tubes]
        radii = Dict(tube.name => tube.diameter / 2 for tube in sys.tubes)
        topo = V3BeamTopology()
        apply_comer_bending!(sys, radii, topo)
        for (tube, GJ) in zip(sys.tubes, torsion)
            radius = radii[tube.name]
            membrane_stiffness =
                V3Kite.SurfplanAdapter.resolve_membrane_stiffness(topo, radius)
            EA, GA, EI0 = membrane_linear_rigidities(radius, membrane_stiffness)
            @test (tube.EA, tube.GA, tube.GJ) == (EA, GA, GJ)
            @test tube.EIy === tube.EIz
            @test tube.EIy.EI0 ≈ EI0
            @test tube.EIy(10 * tube.EIy.curvature_knee) < EI0
        end
    end

    include("test_ripple_metrics.jl")

    include("test_turn_rate_id.jl")

    include("test-default_turbulence.jl")

    include("test-interface.jl")

    include("test_replay_settle.jl")

    include("test-turbulence-injection.jl")

    # The two slowest: a 600-step parking run and a 9 s flight replay (see headers).
    include("test_parking_ripple.jl")

    include("test_replay_tracking.jl")

end
nothing
