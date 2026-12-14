# Vendored CPU dependency

The CPU [Cargo workspace](../Cargo.toml) uses a local copy of
[`ark-ec` 0.6.0](ark-ec-0.6.0/README.md). Its
[multi-scalar multiplication patch](ark-ec-0.6.0/src/scalar_mul/variable_base/mod.rs)
reuses the caller’s Rayon thread pool to avoid creating new pools for each
chunk. Cargo selects this copy through the workspace patch configuration.

## Layout

```text
cpu/vendor/
└── ark-ec-0.6.0/
    ├── Cargo.toml                           Vendored crate manifest
    ├── README.md                            Upstream crate overview
    ├── LICENSE-APACHE                       Apache 2.0 license
    ├── LICENSE-MIT                          MIT license
    └── src/scalar_mul/variable_base/mod.rs  Local patch for Rayon pool reuse
```

The dependency’s licenses are in [LICENSE-APACHE](ark-ec-0.6.0/LICENSE-APACHE)
and [LICENSE-MIT](ark-ec-0.6.0/LICENSE-MIT).
