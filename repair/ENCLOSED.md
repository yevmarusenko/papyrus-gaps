# Decisions for the enclosed-hole extension

Recorded on December 20, 2026 UTC before running the four additional meshes through a repair. Local timestamped working notes and checksums, without independent preregistration.

## Question

Can local two-dimensional reconstruction recover previously recorded coordinates behind a compact interruption in a papyrus surface chart? The earlier experiment (LOCK.md) measured strips. This extension measures square holes completely surrounded by a three-node measured frame. It also addresses two actual 3 × 3 gaps in the PHerc0139 mesh, whose missing positions have no reference. A lower distance to a published chart is evidence about predicting that chart. It cannot establish the physical location, continuity of papyrus, absence of layer switches or legibility.

## Source split and selection

I developed this on PHerc0139. This included sweeps of regularization strength, order and error metrics. I also examined two actual 3 × 3 holes there at grid row/column (134,72) and (270,245), using zero-based indexing. PHerc0009B and PHerc0841 provided earlier strip results. Their enclosed results will be secondary comparisons on known scrolls. They are not counted in the fresh group.

The four additional test scrolls are PHerc0211, PHerc0306B, PHerc0343 and PHerc0814. Their public source manifest digest is 1a061d6e757bfa1e354b633ad8c485fd2e3ae6eb8d8fd60a7183a8803489b422. A separate data preparer selected the four largest eligible lead meshes by object size before reading coordinates and checked coverage without running or reading the repair code. The 9 × 9 grid has 2,045 complete tiles in total. 11 × 11 counts come from the experiment. The selection favors larger 2025 charts. Additional/README describes selection.

## Test and denominators

Run holes_benchmark.py unchanged on each source independently. For each of sizes 3 and 5 separately, use every full non-overlapping tile, step size equal to the side of the complete tile (9 or 11), origin (0,0). Exclude imperfect outer margins, incomplete tiles and degenerate cases as counted by the code. Record any failure and do not silently replace cases. Require finite nonnegative XYZ at every source site for this masking test. Replace the center with NaNs for all methods and screening. Use coordinates only. Store each tile statistic. A case has 9 or 25 missing sites. Adjacent tiles, corresponding areas at different sizes and nodes from any one scroll are dependent.

## Primary comparison

Compare sheet against arc at each size. Sheet uses the order-three polyharmonic interpolant on the frame and three backtracked length-refinement steps with multiplier 0.5 on local spacing evidence. Arc is the arithmetic mean of horizontal and vertical three-anchor circular-tangent Hermite curves, an independent implementation of the core geometry of tifxyz-doctor on square gaps. Both directions traverse the same number of missing nodes. No cleanup or other full-program behavior is attributed to the comparator.

Measure mean absolute displacement projected on the full reference normal in native voxels across all valid hidden sites of each scroll. Normals use centered differences on complete measured coordinates. Give each of the four scrolls equal weight, keep the sizes separate and report all eight scroll-size means. Report worse cases. A consistent improvement requires a lower mean for each scroll at both sizes. Do not combine this with the strip test or use the screened subset as the primary comparison.

## Diagnostics

* Include the same smooth interpolant before refinement, thin-plate interpolation, discrete biharmonic extension, linear interpolation, ordinary Hermite, smoothed Hermite, natural cubic, one-direction arcs and the mean of two directional spacing fits. State if a simpler method does better. Compare Euclidean error to catch tangential drift.
* For each source and size report the 95th percentile, maximum, number of sites at or beyond four voxels, count of gradient reversals, and better or worse patches against arc. The four-voxel threshold is a descriptive tail marker carried over from the strip study.
* The secondary guard uses visible data only. Flag the whole gap for row/column arc disagreement above one quarter of the nominal pitch, any completed edge outside 0.75–1.25 pitches, any second difference greater than 0.75 pitches, a cell triangle with cross product below 0.4 square pitches or a diagonal with triangle normals at least 60 degrees apart. Both diagonals are checked. Report both sides of the guard. These are diagnostic cutoffs chosen on engineering grounds, without any calibrated probability of safety.
* Record the most damaging change on the primary metric at each size. If visual illustrations use artificial gaps on old CT crops, show all available sources and make the difference from the primary four explicit. No accuracy claims for real gaps without ground truth. A tool should always write to a separate location and require inspection.
