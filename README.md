# Beat the slime mould — entry

Geometric Steiner railway network optimizer. Practice score 58.8 (5/5 cities beaten).

Run: python entry.py city.json network.json (numpy/scipy only).
58.8
Adaptive Steiner railway: multi-builder 2-edge-connected backbone over peaks with Fermat/T-junction smoothing, then disc-guided edge bending and taut coverage expansion to density-calibrated targets, with rural-peak bridge relaxation. All parameters adapt from city density statistics, deterministic, numpy/scipy only.
Spur absorption by bending adjacent edges plus ratio-ranked rural bridge relaxation (61.3 -> 58.8).
Cities whose real railway already has very high people-near and low detour, or extreme rural satellite peaks, may squeeze margins.
