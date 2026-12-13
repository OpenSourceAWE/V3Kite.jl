# Copyright (c) 2025 Jelle Poland, Bart van de Lint
# SPDX-License-Identifier: MPL-2.0

"""
V3 Kite simulation functions.
Provides high-level functions for creating and running V3 kite simulations.
"""

const V3_MODEL_NAME = "v3"
const V3_RIGID_DYNAMICS_MODEL_NAME = "v3_rigid_dynamics"

"""
    v3_model_name(kite_set::V3KiteConfig) -> String

The model name `kite`'s wing type is serialized under, keeping the name and the
`dynamics_type` a structure is loaded with from ever disagreeing.
"""
v3_model_name(kite_set) = kite_set.wing_type == SymbolicAWEModels.RIGID_DYNAMICS ?
    V3_RIGID_DYNAMICS_MODEL_NAME : V3_MODEL_NAME

"""
    aero_mode_name(mode::AeroSpec) -> Symbol

The name of the aero mode `mode` selects, as in `:AeroDirect`.
"""
aero_mode_name(::SymbolicAWEModels.AeroSpec{M}) where {M} = nameof(M)

"""
Source-geometry tag left out of the settled-state cache key, as the default aero
mode is. See [`settled_state_path`](@ref).
"""
const DEFAULT_STRUC_TAG = "struc_geometry"

"""
    v3_data_path()

Return the path to the V3 data directory bundled with V3Kite.jl.
"""
function v3_data_path()
    return joinpath(pkgdir(@__MODULE__), "data")
end

"""
    V3KiteConfig

Which kite a run flies and how its model is assembled — the part of a project
file KiteUtils has no concept of. The geometry files come from the project
file's `structural_geometry:`, `aero_geometry:` and `vsm_settings:` keys and the
flight condition from its `sim_settings:`, so neither is repeated here.

Loaded from the `kite_settings:` file of a project by
[`V3KiteConfig(filename)`](@ref); see `data/kite_settings_beam.yaml`.
"""
Base.@kwdef mutable struct V3KiteConfig
    wing_type::SymbolicAWEModels.WingType = SymbolicAWEModels.PARTICLE_DYNAMICS
    "`nothing` resolves by `wing_type`: `AeroDirect` for particle, default for rigid"
    aero_mode::Union{Nothing, SymbolicAWEModels.AbstractAeroModel} = nothing
    """
    `KernelBackend` assembles one kernel per component, which a beam wing wants —
    its bodies and joints make the monolithic build the dominant cost.
    """
    backend::SymbolicAWEModels.ModelBackend = SymbolicAWEModels.MonolithBackend()
    "Steps between VSM aero solves; tuned together with `aero_mode`"
    vsm_interval::Int = 1

    "Whether to use the analytical jacobian or not. If `nothing`, the default is used."
    analytic_jacobian::Union{Nothing, Bool} = nothing

    """
    Damping of the *points* the simulation runs with, and the floor settling
    decays down to. Body-frame damping damps a node against its wing frame, which
    only `DYNAMIC` points have — on a beam wing, whose wing nodes are
    `BODY_STATIC` points riding bodies, it reaches nothing.
    """
    body_sim_damping::Vector{Float64} = [0.0, 0.0, 20.0]
    world_sim_damping::Vector{Float64} = [0.0, 0.0, 0.0]

    """
    The same for the structural *bodies*, which is where a beam wing carries its
    mass. Body-frame damping resolves a body's velocity relative to its parent
    wing on the wing's axes, so `[0, 0, 20]` resists motion normal to the wing
    while leaving flight along it alone. Wings are skipped, so a
    `RIGID_DYNAMICS` kite is never damped by these. `nothing` follows the point
    damping through [`beam_damping`](@ref).
    """
    beam_body_damping::Union{Nothing, Vector{Float64}} = nothing
    beam_world_damping::Vector{Float64} = [0.0, 0.0, 0.0]

    """
    Per-axis angular damping of the beam bodies' spin about their own axes,
    `dω/dt -= c .* ω` [1/s], reaching every leading- and trailing-edge body.
    `[0, 20, 0]` resists rotation about the body `y`, which is the chord-flapping
    axis. It resists *absolute* spin, so unlike the joints' Rayleigh `damping` it
    brakes rigid rotation of the wing too, which is why it is zero by default.
    """
    beam_angular_damping::Vector{Float64} = [0.0, 0.0, 0.0]

    """
    Scales every Timoshenko tube's Rayleigh β. The geometry emits β for a modal
    damping ratio of 1 at each element's transverse mode, which is not enough to
    hold the chord modes: under the flight loads they grow until the implicit
    solver stalls. The beam projects fly at `45`; by `5` the chord modes are back
    and the wing overshoots its heading setpoint instead of holding it.
    """
    beam_joint_damping_scale::Float64 = 1.0

    geom::V3GeomAdjustConfig = V3GeomAdjustConfig()
    bridle::V3BridleConfig = V3BridleConfig()

    """
    Mass [kg] redistributed over the wing nodes by chord, `0` keeping what the
    geometry carries. A beam wing keeps its mass in the bodies, so setting this
    there counts gravity twice.
    """
    wing_mass::Float64 = 0.0
    "Leading-edge share of `wing_mass`"
    wing_mass_le_frac::Float64 = 0.75
    "Parasitic drag coefficient spread over the wing nodes, `0` adding none"
    wing_drag_coeff::Float64 = 0.0

    """
    SurfplanAdapter export the beam was built from. `nothing` keeps the linear
    Breukels bending the YAML carries; a directory swaps in the
    curvature-softening Comer-Levy law.
    """
    adapter_dir::Union{Nothing, String} = nothing

    """
    `:settle` runs power-zone settling; `:relaxed_state` skips it and flies
    `init_state` directly, which is what a geometry already relaxed at the
    depower it is flown at needs.
    """
    init_mode::Symbol = :settle
    """
    Relaxed state to start from, see [`relaxed_state_name`](@ref). Settling
    starts from it whenever it is set, which is what makes a geometry whose
    bridle rest lengths disagree with its node positions settleable at all.
    """
    init_state::Union{Nothing, String} = nothing

    """
    Rebuild the serialized model (`data/model_*.bin`) instead of reading it back.
    Needed whenever the equations change; the settled state is untouched.
    """
    remake_model::Bool = false
    """
    Re-run settling instead of loading the cached `data/settled_*.arrow`. Needed
    when the geometry or the flight condition changes.
    """
    remake_settled_state::Bool = false
    brake::Bool = true

    """
    `:spring_net` carries the canopy on the springs of the structural geometry;
    `:membrane` on membrane triangles of its `canopy_fabric`, see
    [`membrane_canopy!`](@ref).
    """
    canopy::Symbol = :spring_net

end

export V3KiteConfig


"""
    resolve_aero_mode(kite_set::V3KiteConfig)

`kite_set.aero_mode` when set, otherwise the default for its wing type: `AeroDirect`
for a particle wing, and the model's own for a rigid one.
"""
function resolve_aero_mode(kite_set::V3KiteConfig)
    isnothing(kite_set.aero_mode) || return kite_set.aero_mode
    kite_set.wing_type == SymbolicAWEModels.RIGID_DYNAMICS && return nothing
    return SymbolicAWEModels.AeroDirect()
end

"""
    load_v3_authoring(path, kite_set::V3KiteConfig; set) -> (sys, transforms)

Load the authoring YAML at `path` with every wing flown as `kite_set.wing_type` and the
canopy `kite_set.canopy` picks, named [`v3_model_name`](@ref).
"""
function load_v3_authoring(path, kite_set::V3KiteConfig; set)
    authored = YAML.load_file(path; dicttype=Dict{String, Any})
    for wing in authored["wings"]["data"]
        wing["dynamics_type"] = string(kite_set.wing_type)
    end
    if kite_set.canopy == :membrane
        kite_set.wing_type == SymbolicAWEModels.PARTICLE_DYNAMICS ||
            error("A membrane canopy needs a particle_dynamics wing.")
        membrane_canopy!(authored)
    elseif kite_set.canopy != :spring_net
        error("canopy is spring_net or membrane, not $(kite_set.canopy).")
    end
    return load_authoring(authored; set, name=v3_model_name(kite_set))
end

"""
    membrane_canopy!(authored) -> authored

Cover each quad of the authoring document's `canopy_faces` with membrane triangles of
its `canopy_fabric` variable and make the quad's two diagonal segments `canopy_slack`.
The quad is split along both diagonals, each of the four triangles at half the fabric's
thickness.
"""
function membrane_canopy!(authored)
    fabric = authored["variables"]["canopy_fabric"]
    faces = authored["canopy_faces"]
    columns = ["model", "youngs_modulus", "poisson_ratio", "thickness", "damping"]
    material = ["sam_membrane", fabric["youngs_modulus"], fabric["poisson_ratio"],
                fabric["thickness"] / 2, fabric["damping"]]
    quads = faces["data"]
    triangles = Any[]
    for (name, wing, (le_i, te_i, te_j, le_j)) in quads
        corners = ([le_i, te_i, te_j], [le_i, te_j, le_j],
                   [le_i, te_i, le_j], [te_i, te_j, le_j])
        for (k, points) in enumerate(corners)
            push!(triangles, Any["$(name)_$k", wing, points, material...])
        end
        slacken_segment!(authored, le_i, te_j)
        slacken_segment!(authored, te_i, le_j)
    end
    faces["headers"] = [faces["headers"]; columns]
    faces["data"] = [[Any[quad..., fill(nothing, length(columns))...] for quad in quads];
                     triangles]
    return authored
end

"""
    slacken_segment!(authored, point_i, point_j)

Give the authoring document's segment between points `point_i` and `point_j` the
`canopy_slack` material.
"""
function slacken_segment!(authored, point_i, point_j)
    headers = authored["segments"]["headers"]
    ends = (findfirst(==("point_i"), headers), findfirst(==("point_j"), headers))
    material = findfirst(==("youngs_modulus"), headers)
    row = only(row for row in authored["segments"]["data"]
               if Set(row[collect(ends)]) == Set((point_i, point_j)))
    row[material] = "canopy_slack"
    return nothing
end

"""
    v3_model(set, sys, kite_set::V3KiteConfig; transforms, vsm_set) -> SymbolicAWEModel

A run of `sys` flown with the aero mode and backend `kite_set` picks.
"""
function v3_model(set, sys, kite_set::V3KiteConfig; transforms, vsm_set)
    mode = resolve_aero_mode(kite_set)
    aero = isnothing(mode) ? Dict{Symbol, SymbolicAWEModels.AbstractAeroModel}() :
        Dict{Symbol, SymbolicAWEModels.AbstractAeroModel}(
            wing.name => mode for wing in sys.wings)
    return SymbolicAWEModel(set, sys; transforms, vsm_set, aero,
                            backend=kite_set.backend)
end

"""
    create_v3_model(project::String; data_path=nothing, kite_set=nothing,
                    settings=nothing) -> SymbolicAWEModel

Build the `SymbolicAWEModel` a project file describes: its geometry from the
`structural_geometry:`, `aero_geometry:` and `vsm_settings:` keys, its flight
condition from `sim_settings:`, and how the model is assembled from
`kite_settings:` (pass `kite_set` to override that file), whose material the
structure carries before the model is built. The model's structure is
`sam.definition`.

`data_path` holds the data directory the project file and everything it points
at are read from, and becomes the active data path. Pass `settings` to override
the project's own, which is what rebuilding a structure to match a recorded log
needs — the log's wind and tether length are not the project's.
"""
function create_v3_model(project::String; data_path=nothing, kite_set=nothing,
                         settings=nothing)
    data_path = project_data_path(project, data_path)
    set_data_path(data_path)
    isnothing(kite_set) && (kite_set = load_kite(project; data_path))

    set = isnothing(settings) ? Settings(project_path(project; data_path)) : settings
    set.v_reel_outs[1] = 0.0

    struc_path = struc_geometry_path(project; data_path)
    @info "Creating V3 kite model" project struc=basename(struc_path) wing_type=kite_set.wing_type

    aero_mode = resolve_aero_mode(kite_set)
    vsm_set = v3_vsm_settings(project,
        aero_geometry_path(project; data_path, aero_mode); data_path)

    sys, transforms = load_v3_authoring(struc_path, kite_set; set)

    set_body_frame_damping!(sys, kite_set.body_sim_damping)
    SymbolicAWEModels.set_world_frame_damping(sys, kite_set.world_sim_damping)
    beam_idxs = beam_body_idxs(sys)
    beam_body = beam_damping(kite_set.beam_body_damping, kite_set.body_sim_damping)
    SymbolicAWEModels.set_body_frame_damping(sys.bodies, beam_body, beam_idxs)
    SymbolicAWEModels.set_world_frame_damping(sys.bodies, kite_set.beam_world_damping,
                                              beam_idxs)
    SymbolicAWEModels.set_angular_damping(sys.bodies,
        kite_set.beam_angular_damping, beam_idxs)

    isempty(transforms) || (transforms[1].elevation = deg2rad(set.elevation))
    place_at_tether_length!(sys, transforms, set.l_tether)
    apply_kite_material!(sys, kite_set)

    return v3_model(set, sys, kite_set; transforms, vsm_set)
end

"""
    place_at_tether_length!(sys, transforms, tether_length) -> sys

Stretch the first tether of `sys` to `tether_length` [m] and place the structure there
by `transforms`.
A `tether_length` of `0`, KiteUtils' "not set", keeps the length the geometry gives.
"""
function place_at_tether_length!(sys, transforms, tether_length)
    if !isempty(sys.tethers) && tether_length > 0
        sys.tethers[1].init_stretched_length = tether_length
    end
    SymbolicAWEModels.place!(sys, transforms)
    return sys
end

"""
    apply_kite_material!(sys, kite_set::V3KiteConfig) -> sys

Set the bridle material a kite carries onto a loaded structure, scale the beam
tubes' Rayleigh damping by `kite_set.beam_joint_damping_scale`, and swap the YAML's
linear Breukels bending for the curvature-softening Comer-Levy law when
`kite_set.adapter_dir` names the export the beam was built from. All three are no-ops
on a geometry that has neither bridle tethers nor beam tubes.
"""
function apply_kite_material!(sys, kite_set::V3KiteConfig)
    if !isnothing(kite_set.adapter_dir) && isdir(kite_set.adapter_dir)
        SurfplanAdapter.apply_comer_bending!(sys, kite_set.adapter_dir,
            SurfplanAdapter.V3BeamTopology(bridle = kite_set.bridle))
        @info "Comer-Levy bending applied" tubes=length(sys.tubes)
    end
    SurfplanAdapter.apply_bridle_material!(sys, kite_set.bridle)
    if kite_set.beam_joint_damping_scale != 1.0
        for tube in sys.tubes
            tube.model.damping *= kite_set.beam_joint_damping_scale
        end
    end
    return sys
end

"""
    build_v3_model(project; data_path=nothing, remake_model=nothing,
                   remake_settled_state=nothing, kite_set=nothing,
                   settle=nothing) -> SymbolicAWEModel

Bring up the model a project file describes, ready to step. Both `remake` flags
default to the project's `remake_model` / `remake_settled_state`; they are independent
caches, the serialized equations and the settled geometry.

`init_mode: settle` runs power-zone settling at the flight condition of the
project's `sim_settings:`, starting from the kite's `init_state` when it has one.
`init_mode: relaxed_state` skips settling and restores that state onto the loaded
geometry instead, for a kite already relaxed at the depower it is flown at —
restoring after `init!` rather than before, so the rest lengths stay the ones the
state was relaxed against.
"""
function build_v3_model(project; data_path=nothing, remake_model=nothing,
                        remake_settled_state=nothing, kite_set=nothing, settle=nothing)
    data_path = project_data_path(project, data_path)
    set_data_path(data_path)
    isnothing(kite_set) && (kite_set = load_kite(project; data_path))
    isnothing(remake_model) && (remake_model = kite_set.remake_model)
    isnothing(remake_settled_state) &&
        (remake_settled_state = kite_set.remake_settled_state)
    set = Settings(project_path(project; data_path))

    kite_set.init_mode in (:settle, :relaxed_state) ||
        error("init_mode must be :settle or :relaxed_state, got " *
              "$(kite_set.init_mode) in the kite_settings of $project")

    if kite_set.init_mode === :relaxed_state
        isnothing(kite_set.init_state) &&
            error("init_mode is :relaxed_state but no init_state is set in " *
                  "the kite_settings of $project")
        sam = create_v3_model(project; data_path, kite_set)
        set_depower!(sam.definition, set.depower / 100.0, 0.0, kite_set.geom)
        set_steering!(sam.definition, 0.0, kite_set.geom)
        sam.definition.winches[1].brake = kite_set.brake
        # without this, init!'s model binary lands in data_path, unswept by bin/delete_cache_files
        with_model_cache(default_cache_path(data_path)) do
            SymbolicAWEModels.init!(sam; remake=remake_model,
                                    remake_vsm=true,
                                    analytic_jacobian=kite_set.analytic_jacobian)
        end
        state_path = project_file(project, kite_set.init_state; data_path)
        start_from_state!(sam, state_path) ||
            error("No relaxed state at $state_path; run " *
                  "examples/relax_bridle.jl for this geometry first")
        @info "Started from the relaxed state" state_path
        return sam
    end

    isnothing(settle) && (settle = load_settle(project; data_path, kite_set))
    settle.v_wind = set.v_wind
    settle.tether_length = set.l_tether
    settle.g_earth = set.g_earth
    settle.start_depower = set.depower + 10.0

    el_rad = deg2rad(set.elevation)
    position = [cos(el_rad) * set.l_tether, 0.0, sin(el_rad) * set.l_tether]
    sam, _, failed = settle_wing(settle;
        position, velocity=[0.0, 0.0, 0.0], heading=0.0, steering=0.0,
        depower=set.depower / 100.0, wind_vec=[set.v_wind, 0.0, 0.0],
        data_path, remake_model, remake_settled_state)
    failed && error("Settling failed for $project")
    set_run_value!(sam, :winches, 1, :brake, kite_set.brake)
    return sam
end
