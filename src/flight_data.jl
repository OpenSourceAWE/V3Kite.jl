# Copyright (c) 2025 Jelle Poland, Bart van de Lint
# SPDX-License-Identifier: MPL-2.0

# Flight data loading and processing utilities for V3 kite validation.
# Loads HDF5 flight data files with ekf_output and flight_data groups.

# Video frame mapping reference: video_frame 7182 = UTC 15:36:31.0
const VIDEO_FRAME_REF = 7182
const UTC_REF_SECONDS = 15*3600 + 36*60 + 31.0
const VIDEO_FPS = 29.97

"""
    parse_time_to_seconds(time_str::String)

Parse "HH:MM:SS" or "HH:MM:SS.sss" to seconds since midnight.
"""
function parse_time_to_seconds(time_str::String)
    parts = split(time_str, ":")
    h = parse(Int, parts[1])
    m = parse(Int, parts[2])
    s = parse(Float64, parts[3])
    return h * 3600.0 + m * 60.0 + s
end

"""
    utc_to_video_frame(utc_seconds::Float64)

Convert UTC time (seconds since midnight) to video frame number.
"""
function utc_to_video_frame(utc_seconds::Float64)
    return round(Int,
        VIDEO_FRAME_REF +
        (utc_seconds - UTC_REF_SECONDS) * VIDEO_FPS)
end

"""
    unix_to_utc_seconds(unix_timestamp::Float64)

Convert Unix timestamp to UTC seconds since midnight.
"""
function unix_to_utc_seconds(unix_timestamp::Float64)
    dt = Dates.unix2datetime(unix_timestamp)
    return Dates.hour(dt)*3600 + Dates.minute(dt)*60 +
           Dates.second(dt) + Dates.millisecond(dt)/1000
end

"""
    load_flight_data(h5_path::String)

Load flight data from an HDF5 file containing `ekf_output`
and `flight_data` groups.

Datasets from `ekf_output` are prefixed with `ekf_` (e.g.,
`kite_roll` becomes `ekf_kite_roll`). Datasets from
`flight_data` keep their original names. Non-Float64 datasets
(strings, integers) are skipped.

Returns a NamedTuple with all datasets as Float64 vectors.
"""
function load_flight_data(h5_path::String)
    @info "Loading flight data from: $h5_path"
    data = Dict{Symbol, Vector{Float64}}()

    h5open(h5_path, "r") do fid
        # ekf_output datasets with "ekf_" prefix
        if haskey(fid, "ekf_output")
            grp = fid["ekf_output"]::HDF5.Group
            for name in keys(grp)
                obj = grp[name]
                obj isa HDF5.Dataset || continue
                ds = read(obj)
                if eltype(ds) <: Real
                    data[Symbol("ekf_", name)] =
                        convert(Vector{Float64}, ds)
                end
            end
        end

        # flight_data datasets without prefix
        if haskey(fid, "flight_data")
            grp = fid["flight_data"]::HDF5.Group
            for name in keys(grp)
                obj = grp[name]
                obj isa HDF5.Dataset || continue
                ds = read(obj)
                if eltype(ds) <: Real
                    data[Symbol(name)] =
                        convert(Vector{Float64}, ds)
                end
            end
        end
    end

    col_names = Tuple(keys(data))
    return NamedTuple{col_names}(
        Tuple(data[k] for k in col_names))
end

"""
    find_indices_by_utc(data, start_utc, end_utc)

Find row indices corresponding to a UTC time range.

# Arguments
- `data`: NamedTuple with `unix_time` or `time` field
- `start_utc`: Start time as "HH:MM:SS" or "HH:MM:SS.sss"
- `end_utc`: End time as "HH:MM:SS" or "HH:MM:SS.sss"

# Returns
- `(start_idx, end_idx)` tuple of row indices
"""
function find_indices_by_utc(data,
        start_utc::String,
        end_utc::Union{String, Nothing}=nothing)
    start_sec = parse_time_to_seconds(start_utc)
    end_sec = isnothing(end_utc) ? Inf :
        parse_time_to_seconds(end_utc)

    start_idx = nothing
    end_idx = nothing

    time_col = hasproperty(data, :unix_time) ?
        data.unix_time : data.time

    for (i, unix_t) in enumerate(time_col)
        utc_sec = unix_to_utc_seconds(unix_t)
        if isnothing(start_idx) && utc_sec >= start_sec
            start_idx = i
        end
        if utc_sec <= end_sec
            end_idx = i
        end
    end

    if isnothing(start_idx) || isnothing(end_idx)
        error("Could not find UTC range " *
              "$start_utc to $end_utc in data")
    end

    return start_idx, end_idx
end

"""
    limit_by_utc(data, start_utc, end_utc)

Limit data to UTC time range. Normalizes time to start at 0
and adds a video_frame column.

# Arguments
- `data`: NamedTuple with time and unix_time fields
- `start_utc`: Start time as "HH:MM:SS" or "HH:MM:SS.sss"
- `end_utc`: End time as "HH:MM:SS" or "HH:MM:SS.sss"

# Returns
- `(data, start_idx)`: Sliced NamedTuple and starting index
"""
function limit_by_utc(data,
        start_utc::String,
        end_utc::Union{String, Nothing}=nothing)
    start_idx, end_idx = find_indices_by_utc(
        data, start_utc, end_utc)
    end_str = isnothing(end_utc) ? "end" : end_utc
    @info "UTC range $start_utc to $end_str" *
        " -> rows $start_idx to $end_idx"

    # Slice each vector
    sliced = NamedTuple{keys(data)}(
        Tuple(v[start_idx:end_idx] for v in data))

    # Video frames from unix timestamps
    video_frames = [
        Float64(utc_to_video_frame(
            unix_to_utc_seconds(t)))
        for t in sliced.unix_time]

    # Normalize time to start at 0
    t0 = sliced.time[1]
    normed_time = sliced.time .- t0

    sliced = merge(sliced, (
        time=normed_time, video_frame=video_frames))

    @info "Video frame range:" *
        " $(video_frames[1]) to $(video_frames[end])"

    return sliced, start_idx
end

"""
    add_distance_column(data)

Add distance and cumulative_distance columns to flight data.
Calculates 3D Euclidean distance between consecutive kite
positions using ekf_kite_position_x/y/z.
"""
function add_distance_column(data)
    n = length(data.time)
    distances = zeros(Float64, n)
    cumulative_distances = zeros(Float64, n)

    for i in 2:n
        dx = data.ekf_kite_position_x[i] -
            data.ekf_kite_position_x[i-1]
        dy = data.ekf_kite_position_y[i] -
            data.ekf_kite_position_y[i-1]
        dz = data.ekf_kite_position_z[i] -
            data.ekf_kite_position_z[i-1]
        distances[i] = sqrt(dx^2 + dy^2 + dz^2)
        cumulative_distances[i] =
            cumulative_distances[i-1] + distances[i]
    end

    return merge(data, (distance=distances,
        cumulative_distance=cumulative_distances))
end

"""
    find_closest_trajectory_index(data, query_pos;
        start_idx=1)

Find the data index whose (x, y, z) position is closest to
`query_pos`. Searches forward from `start_idx` to avoid
matching already-passed trajectory segments.
"""
function find_closest_trajectory_index(data, query_pos;
        start_idx=1)
    best_idx = start_idx
    best_dist2 = Inf
    for i in start_idx:length(data.time)
        dx = data.ekf_kite_position_x[i] - query_pos[1]
        dy = data.ekf_kite_position_y[i] - query_pos[2]
        dz = data.ekf_kite_position_z[i] - query_pos[3]
        d2 = dx^2 + dy^2 + dz^2
        if d2 < best_dist2
            best_dist2 = d2
            best_idx = i
        end
    end
    return best_idx
end

"""
    get_row_at_distance(data, target_dist)

Interpolate all fields of `data` at a given cumulative
distance. Uses `searchsortedlast` on `cumulative_distance`
to find the bracketing interval and linearly interpolates.

Returns a NamedTuple with the same fields as `data`.
"""
function get_row_at_distance(data, target_dist)
    cd = data.cumulative_distance
    idx = clamp(searchsortedlast(cd, target_dist), 1, length(cd) - 1)
    d0, d1 = cd[idx], cd[idx + 1]
    alpha = (d1 > d0) ?
        clamp((target_dist - d0) / (d1 - d0), 0.0, 1.0) :
        0.0
    ks = keys(data)
    vals = Tuple(
        (1 - alpha) * data[k][idx] +
        alpha * data[k][idx + 1]
        for k in ks)
    return NamedTuple{ks}(vals)
end

"""
    interpolate_flight_data(data, n_substeps)

Linearly interpolate flight data to create `n_substeps`
points between each pair of original data points.
"""
function interpolate_flight_data(data, n_substeps)
    n_original = length(data.time)
    n_interp = (n_original - 1) * n_substeps + 1

    interp_data = Dict{Symbol, Vector}()

    for field in keys(data)
        eltype_field = eltype(data[field])
        interp_values = Vector{eltype_field}(
            undef, n_interp)

        for i in 1:(n_original-1)
            start_idx = (i-1) * n_substeps + 1
            val_i = data[field][i]
            val_next = data[field][i+1]

            for j in 0:(n_substeps-1)
                idx = start_idx + j
                alpha = j / n_substeps

                if ismissing(val_i) || ismissing(val_next)
                    interp_values[idx] = missing
                else
                    interp_values[idx] =
                        (1 - alpha) * val_i +
                        alpha * val_next
                end
            end
        end

        interp_values[end] = data[field][end]
        interp_data[field] = interp_values
    end

    col_names = Tuple(keys(data))
    return NamedTuple{col_names}(
        Tuple(interp_data[k] for k in col_names))
end

"""
    update_sys_struct_from_data!(sam, row;
        extra_vel_body_x=0.0,
        config=V3GeomAdjustConfig())

Pose the run `sam` as a single data row flies: the wing's elevation, azimuth and
heading by its first transform, and the velocities of its points and bodies. Sets the
wind, and the brake, steering and depower of its definition, which the next fresh
`reinit!` takes into the run.

# Arguments
- `sam`: The model whose run is posed
- `row`: NamedTuple with x, y, z, vx, vy, vz, heading, steering, depower and
  wind_vec fields, and optionally omega_b
- `extra_vel_body_x`: Extra velocity in body x direction
- `config`: Geometry adjustment config for tape reductions
"""
function update_sys_struct_from_data!(sam, row;
        extra_vel_body_x=0.0,
        config::V3GeomAdjustConfig=V3GeomAdjustConfig())
    sys = sam.definition
    transform = sam.transforms[1]

    sam.set.wind_vec = KiteUtils.MVec3(row.wind_vec)

    R_b_w = calc_R_b_w(sam)

    aim_transform!(transform, row)
    SymbolicAWEModels.reposition!(sam, [transform])

    # apply vel with optional extra velocity in body x
    data_vel = [row.vx, row.vy, row.vz]
    extra_vel_w = extra_vel_body_x * R_b_w[:, 1]
    omega_b = hasproperty(row, :omega_b) ? collect(row.omega_b) : zeros(3)
    omega_w = R_b_w * omega_b
    wing_pos = run_value(sam, :wings, 1, :pos_w)
    for i in eachindex(sys.points)
        pos = run_value(sam, :points, i, :pos_w)
        transform_frac = pos ⋅ normalize(wing_pos) / norm(wing_pos)
        set_run_value!(sam, :points, i, :vel_w, transform_frac *
            (data_vel + extra_vel_w + cross(omega_w, pos - wing_pos)))
    end
    # A beam wing's nodes ride the bodies, so the imposed state needs them to carry it too.
    for b in eachindex(sys.bodies)
        pos = run_value(sam, :bodies, b, :pos_w)
        set_run_value!(sam, :bodies, b, :vel_w,
                       data_vel + extra_vel_w + cross(omega_w, pos - wing_pos))
        set_run_value!(sam, :bodies, b, :ω_b,
                       run_value(sam, :bodies, b, :R_b_to_w)' * omega_w)
    end

    sys.winches[1].brake = true
    set_controls!(sys, row.steering, row.depower, config)
end

"""
    aim_transform!(transform, row; heading=row.heading)

Point `transform` at the elevation and azimuth of the row's position `x, y, z` [m], at
`heading` [rad].
"""
function aim_transform!(transform, row; heading=row.heading)
    data_pos = [row.x, row.y, row.z]
    transform.elevation = KiteUtils.calc_elevation(data_pos)
    transform.azimuth = KiteUtils.azimuth_east(data_pos)
    transform.heading = heading
    return transform
end

const LIDAR_HEIGHTS = (40, 60, 80, 100, 120, 140, 160, 180,
    200, 220, 240, 250)

"""
    interpolate_lidar_wind(raw, altitude) ->
        (wdir, wh, wv)

Linearly interpolate the per-altitude lidar fields at the
given `altitude` [m] and return wind direction (rad,
ENU/math convention — CCW from East, "wind to" direction),
horizontal speed (m/s), and vertical speed (m/s, +up).

The lidar `Wind_Direction_deg` is in meteorological
convention (degrees CW from North, "wind from"); converted
via `wdir_enu = deg2rad(270° − wdir_lidar)`. `Z-wind` is
+up and matches ENU directly (no sign flip). Adjacent
direction samples are unwrapped to the shortest arc before
the lerp. Altitudes outside `[40, 250]` m are clamped.
"""
function interpolate_lidar_wind(raw, altitude)
    h_clamped = clamp(Float64(altitude),
        Float64(LIDAR_HEIGHTS[1]),
        Float64(LIDAR_HEIGHTS[end]))
    upper_idx = findfirst(>=(h_clamped), LIDAR_HEIGHTS)
    if isnothing(upper_idx)
        upper_idx = length(LIDAR_HEIGHTS)
    end
    lower_idx = max(1, upper_idx - 1)
    h_lo = LIDAR_HEIGHTS[lower_idx]
    h_hi = LIDAR_HEIGHTS[upper_idx]
    t = h_lo == h_hi ? 0.0 :
        (h_clamped - h_lo) / (h_hi - h_lo)
    # Lidar direction: deg CW from N (wind from).
    # Convert to ENU rad (CCW from E, wind to).
    wdir_lo = deg2rad(270.0 - getproperty(raw,
        Symbol("$(h_lo)m_Wind_Direction_deg")))
    wdir_hi = deg2rad(270.0 - getproperty(raw,
        Symbol("$(h_hi)m_Wind_Direction_deg")))
    wh_lo = getproperty(raw,
        Symbol("$(h_lo)m_Wind_Speed_m_s"))
    wh_hi = getproperty(raw,
        Symbol("$(h_hi)m_Wind_Speed_m_s"))
    wv_lo = getproperty(raw,
        Symbol("$(h_lo)m_Z-wind_m_s"))
    wv_hi = getproperty(raw,
        Symbol("$(h_hi)m_Z-wind_m_s"))
    d = wdir_hi - wdir_lo
    if d > π
        wdir_hi -= 2π
    elseif d < -π
        wdir_hi += 2π
    end
    wdir = wdir_lo * (1 - t) + wdir_hi * t
    wh   = wh_lo   * (1 - t) + wh_hi   * t
    wv   = wv_lo   * (1 - t) + wv_hi   * t
    return wdir, wh, wv
end

"""
    compute_wind_vec(raw, altitude;
        speed_source=:ekf, dir_source=:ekf) ->
        Vector{Float64}

Wind vector in the world (ENU) frame at the kite's
altitude. Magnitude (`norm`) comes from `speed_source`,
unit direction (`normalize`) from `dir_source`. When the
two match, returns the source's own vector unchanged.

Each source may be `:ekf` (uses `raw.ekf_wind_*`,
altitude ignored) or `:lidar` (interpolates per-altitude
lidar fields via `interpolate_lidar_wind`).
"""
function compute_wind_vec(raw, altitude;
        speed_source=:ekf, dir_source=:ekf)
    speed_vec = wind_vec_from_source(
        raw, altitude, speed_source)
    speed_source === dir_source && return speed_vec
    dir_vec = wind_vec_from_source(
        raw, altitude, dir_source)
    return norm(speed_vec) .* normalize(dir_vec)
end

function wind_vec_from_source(raw, altitude, source)
    if source === :ekf
        wdir = raw.ekf_wind_direction
        wh   = raw.ekf_wind_speed_horizontal
        wv   = raw.ekf_wind_speed_vertical
    elseif source === :lidar
        wdir, wh, wv = interpolate_lidar_wind(raw,
            altitude)
    else
        error("Unknown wind source: $source " *
            "(expected :ekf or :lidar)")
    end
    return [wh * cos(wdir), wh * sin(wdir), wv]
end
