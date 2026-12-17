# Copyright (c) 2026 Bart van de Lint
# SPDX-License-Identifier: MPL-2.0

# Runs `examples/flight_replay.jl` on the particle wing, the 9 s straight-to-right-turn
# window of 2025-10-09, and holds the simulated kite to the recorded one. It is the
# slowest test in the suite: settling and replaying take about 20 minutes.

using Test
using LinearAlgebra
using Pkg
using V3Kite
using KiteUtils: set_data_path, get_data_path, load_log

const REPLAY_REPO = dirname(@__DIR__)

kite_track(log) = [[x[end], y[end], z[end]] for (x, y, z) in
                   zip(log.syslog.X, log.syslog.Y, log.syslog.Z)]

@testset "Flight replay follows the recorded right turn" begin
    examples = joinpath(REPLAY_REPO, "examples")
    project = "system_psm_replay.yaml"
    kite_set = load_kite(project)
    start_utc, end_utc = replay_maneuver(load_replay(project))[2:3]
    artifacts_toml = joinpath(examples, "Artifacts.toml")
    flight_data = Pkg.Artifacts.artifact_path(
        Pkg.Artifacts.artifact_hash("flight_data", artifacts_toml))
    h5_path = joinpath(flight_data, "flight_data", "ekf_awe_2025-10-09.h5")

    old_data_path = get_data_path()
    set_data_path(v3_data_path())
    sim_name, data_name = replay_log_names(h5_path, start_utc, end_utc, kite_set.geom)
    rm.(joinpath.(v3_data_path(), [sim_name, data_name] .* ".arrow"); force = true)
    replay_env = filter(((name, _),) -> name ∉ ("JULIA_LOAD_PATH", "JULIA_PROJECT"), ENV)
    replay_env["V3KITE_PROJECT"] = "psm_replay"
    # Pkg.test's load path has no @stdlib, which the examples environment loads from
    replay_cmd = setenv(`$(Base.julia_cmd()) --project=$examples -t auto
                         $(joinpath(examples, "flight_replay.jl"))`, replay_env)
    replay_output = tempname()
    replay_ran = open(replay_output, "w") do io
        success(pipeline(replay_cmd; stdout = io, stderr = io))
    end
    replay_ran || @error "flight_replay.jl failed" output = last(read(replay_output, String),
                                                                  4000)
    @test replay_ran
    sim_log, data_log = load_log(sim_name), load_log(data_name)
    set_data_path(old_data_path)

    sim_track, data_track = kite_track(sim_log), kite_track(data_log)
    n = min(length(sim_track), length(data_track))
    position_error = [norm(sim_track[i] - data_track[i]) for i in 1:n]
    duration = sim_log.syslog.time[n] - sim_log.syslog.time[1]
    @test duration > 8.5
    @test sum(position_error) / n < 12.0   # [m] mean distance to the recorded kite
    @test position_error[end] < 30.0       # [m] distance at the end of the turn
    tether_force = first.(sim_log.syslog.winch_force)
    recorded_force = first.(data_log.syslog.winch_force)
    @test tether_force[1] ≈ recorded_force[1] rtol = 0.15
    @test maximum(tether_force[1:20]) < 1.5 * recorded_force[1]
end
