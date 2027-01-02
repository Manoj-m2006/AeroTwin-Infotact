# Known Limitations & Scope Boundaries

1. **Simulated Reference Data:** All 1D, 2D, and 3D reference temperature fields and sensor CSVs are generated numerically (FDM / FEM) rather than measured on an instrumented gas-turbine test rig.
2. **Material Properties:** While `case_002` introduces linear temperature-dependent $k(T)$ and $c_p(T)$ for Inconel 718, `heat1d`, `heat2d`, and `case_001` use constant isotropic properties, and density $\rho$ is held constant.
3. **Simplified Blade Geometry:** The 3D blade is a lofted/twisted NACA 0012 extrusion without internal cooling passages, film-cooling holes, or thermal barrier coatings (TBC).
4. **Inverse Problem Identifiability & Generalization:** Synthetic inverse experiments estimate a single scalar parameter ($\alpha$) under known geometry, BCs, and $\mathcal{N}(0, 1.5^2)\ ^\circ\text{C}$ sensor noise. While $\alpha$ is recovered within 0.59%, sparse 8-sensor supervision with Adam-only optimization yields 30.43 °C test RMSE (and 60.36 °C val RMSE near the tip). Real-world inverse problems face coupled uncertainties in gas temperature, radiation, and spatially varying $h$.
5. **Corner-Singularity Boundary Layer (3D):** Where the cooled root ($z=0$) meets the thin hot-gas trailing edge, steep local gradients produce the peak 3D PINN error (`87.04 °C` MaxAE at `xyz = (79.9, 0.0, 0.0) mm`), whereas mid-span MAE is `12.68 °C`.
