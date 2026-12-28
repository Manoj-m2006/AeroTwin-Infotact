# Known Limitations & Scope Boundaries

1. **Simulated Reference Data:** All 1D, 2D, and 3D reference temperature fields and sensor CSVs are generated numerically (FDM / FEM) rather than measured on an instrumented gas-turbine test rig.
2. **Constant Material Properties:** The current models assume constant, temperature-independent isotropic thermal conductivity $k$, density $\rho$, and specific heat $c_p$. Real turbine superalloys exhibit temperature-dependent $k(T)$ and $c_p(T)$.
3. **Simplified Blade Geometry:** The 3D blade is a lofted/twisted NACA 0012 extrusion without internal cooling passages, film-cooling holes, or thermal barrier coatings (TBC).
4. **Inverse Problem Identifiability:** Synthetic inverse experiments estimate a single scalar parameter (e.g., $\alpha$ or $h$) under known geometry and boundary conditions with controlled Gaussian noise; real-world inverse problems face coupled uncertainties in gas temperature, radiation, and spatially varying $h$.
