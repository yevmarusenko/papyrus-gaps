# Registered test plan for the gap repair experiment

19 December 2026 UTC. No test cases viewed when writing this plan. The reference is a public recorded surface, not independent proof of papyrus anatomy or writing.

## Problem

A trace sometimes stops and resumes across an internal gap. Straight lines can cut through a curved sheet. A curved bridge based on the two ends can also be wrong, particularly when an end estimate is noisy. Can CT evidence along the entire crossing improve reconstruction? Which repairs should be left for manual tracing?

The intended application is recovering a short internal rectangular omission within one continuous recto patch. It is unsafe to assume a connection across a physical tear, an occlusion, or two separate windings. The method leaves the source unchanged. Never infer ink or text from an interpolated coordinate.

## Samples and split

Use only documented, licence-compatible, aligned level-zero CT and TIFXYZ traces. The sampler selects patches by geometry, availability of all boundary anchors, and margins. It cannot select them by method performance. Use PHerc0139 as the development scroll and reserve PHerc0841 and PHerc0009B for the first locked comparison. If unavailable, declare a substitute before evaluating it. At least one whole scroll must remain unseen during development. Variants using the test results become exploratory.

On each crop, hide a complete band across the patch at widths 2, 3, 4 and 5 grid nodes, for both grid axes. Include every eligible start with three observed nodes on each side. Use no hidden coordinate, normal, tangent, residual or label in reconstruction. The interface receives just those two banks of three observed samples per row, the gap width and the CT block. A model allowed to see surrounding complete rows would be solving an easier inpainting problem.

## Comparison

- Straight-line interpolation.
- Cubic Hermite with the first adjacent difference on each side.
- Natural cubic spline using all six bank columns.
- A geometry-only estimate using the same path as the CT method.
- The candidate using the scan. Include an ablation with the scan deliberately misregistered solely for a negative control.

Primary outcome is mean absolute displacement normal to the original local reference, in scan voxels. Also report Euclidean distance, 95th percentile absolute normal distance and count of displacements of at least four voxels. The latter is a large-error indicator only. Adjacent windings and different parts of the same sheet can touch. One cannot determine winding identity from a distance cutoff. Separately inspect local orientation reversals and changes to known nodes.

Average gaps within each crop and crops within each scroll. Present both scrolls individually even if they disagree. Overlapping gaps are dependent. Avoid p values, headline statistics inflated by the count of vertices, and unsupported claims of generalization.

Report results both at full coverage and when declining uncertain repairs. At lower coverage compare all alternatives on the *same accepted sites*, and show whether rejection finds risk relative to a geometry-only indicator. Selection uses observables only. Never use the reference to choose which method a case receives.

## Stopping rule

First compare the frozen implementation with all controls, including poor outcomes. Prioritize the method only if improvement at the same sites is meaningful on held-out real data and no new large failure mode dominates. A failed check, an insufficient number of eligible gaps or incompatible reference data means no prize claim. Preserve machine-readable evidence. Visual comparisons should show representative locations plus the most damaging change. No claims about human scroll users or discoveries without direct evidence.
