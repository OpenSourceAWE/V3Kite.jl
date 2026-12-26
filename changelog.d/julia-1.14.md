### Added
- Julia 1.14 is supported, with its own `Manifest-v1.14.toml.default` and in the CI. `bin/install`, `bin/create_sys_image` and `bin/update_default_manifests` accept juliaup channels with a suffix, such as `+1.14+opt`, and use the manifest of the version without it. If only `1.14+opt` is installed, `1.14` means that channel; the menu of `bin/install -i` offers both.
