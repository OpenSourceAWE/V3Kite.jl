### Fixed
- Every model V3Kite builds carries the kite settings' `wing_mass` and `wing_drag_coeff` on its wing nodes, so a caller no longer spreads them itself after `init!`, where they no longer reach the run. The flight replay, whose settings set 11 kg and 0.07, now flies with them. A settled state's cache name carries both when they are set.
