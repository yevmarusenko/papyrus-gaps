# What changed, and where it failed

The unit is a native scan voxel. All results are local. The evaluation asks how well one can recover a recorded chart after hiding known points. There is no independent surface label inside a real opening.

## Missing shapes observed in the archive

The additional 54 charts were selected without looking at repair scores. We excluded eight whole charts with out-of-volume coordinates. Among the remaining 46, the program listed 66 small interior locations. It declined 27 for frame or shape reasons and another 14 for geometry. It allowed **25 for visual inspection**, covering 169 absent nodes in six PHerc1447 charts. Sixteen of those openings were nonrectangular. The two actual 3 × 3 gaps on the earlier PHerc0139 chart are separate. The [reader](examples/reader.html) includes these two, the largest qualifying PHerc1447 footprint and its largest disagreement case.

The archive yielded 98 eligible template instances and 63 unique oriented masks. These include 67 nonrectangular instances. Each mask comes from a locally complete frame. PHerc1447 supplies 92 instances. Fifty-nine instances came from charts with out-of-bounds points elsewhere and one from a debug-labeled chart. Only the shape was used there. No invalid charts supplied scoring coordinates.

### Transfer to measured patches

Each complete, disjoint 11 × 11 tile receives a centered mask from a fixed cycle. The fit sees the tight rectangle plus three measured rows or columns on each side. It also sees every surviving point inside. We withhold the reference sites before estimating or screening. For each predicted position, take the absolute dot product of the error vector with the unit normal computed by centered differences on the original chart. Average over sites of a specimen first, then over specimens. This avoids the largest specimen determining the headline.

| Specimen | Patches | Sites | Arc | Smooth | Sheet | Sites ≥4, arc → sheet |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0139 | 15,482 | 102,154 | 0.447 | 0.316 | 0.306 | 323 → 115 |
| PHerc0800 | 182 | 1,174 | 0.632 | 0.528 | 0.504 | 2 → 0 |
| PHerc0814 | 2,372 | 15,703 | 0.456 | 0.329 | 0.320 | 53 → 27 |
| PHerc0841 | 517 | 3,415 | 0.916 | 0.697 | 0.691 | 113 → 82 |
| PHerc1447 | 2,306 | 15,204 | 0.790 | 0.627 | 0.616 | 295 → 181 |
| **All cases, equal specimen means** | **20,859** | **137,650** | **0.648** | **0.499** | **0.488** | **786 → 405** |

[Detailed table](results/footprints.csv) · [Assignment plan](repair/FOOTPRINTS.md) · [Independent recomputation](shape-review/audit.py)

The smooth method accounts for 92.65% of the absolute mean improvement. Refinement helps another 2.36% relative to smooth and improves 12,100 of 20,859 patches. Its large-error count increases against smooth on PHerc0841 and PHerc1447. Independent thin-plate and discrete bending comparisons give 0.558 and 0.597 voxels.

In a post hoc check restricted to nonrectangular templates from valid, non-debug charts and evaluation on non-debug charts, the same comparison over 5,293 patches and 48,042 sites gives 0.738, 0.556 and 0.538 voxels. This result depends on a subset chosen after the primary analysis.

### Examples where a proposal is harmful

| Case | Zero-based row, column | Arc | Smooth | Sheet | Decision |
|---|---|---:|---:|---:|---|
| Largest mean deterioration on PHerc0139, segment 20260227000000 | 37, 334 | 2.142 | 30.854 | 26.177 | Hold |
| Largest mean deterioration among accepted geometry on PHerc0841, segment 20260220214732 | 103, 213 | 1.099 | 0.810 | 2.550 | Inspect |

The worst single site reached 87.826 voxels on PHerc0814, segment 20250926203608 at patch 124, 1070. It was flagged. Gradient reversals increased from 11 for arc to 14 for sheet. All 14 were flagged. Among 18,973 patches passing the guard, error averaged 0.474, 0.371 and 0.358 voxels. Counts ≥4 were 71, 25 and 23. The worst passing sheet error was 5.732 voxels. The screen uses the sheet proposal and both arc directions. Its subset is a secondary diagnostic.

The four-voxel cutoff is descriptive. It has no special anatomical status. Interacting layers can touch, the reference may itself be poor, and a plausible coordinate may lie on the wrong side of a gap. No tiles overlapped within a chart and no exact duplicate hidden XYZ triples surfaced. We found 452 sites within ten voxels of a hidden site on another chart. Rows, nearby tiles and charts from the same specimen are dependent. Avoid treating site counts as independent statistical evidence.

## Earlier square comparison

Before the archive extension we fixed a [separate comparison on four additional scrolls](repair/ENCLOSED.md). The equal-scroll mean dropped by 11.7% on 3 × 3 holes and 26.8% on 5 × 5 holes. The prespecified target of improvement in every scroll and size **failed** at PHerc0306B for 3 × 3 holes. A thin-plate fit also beat the refined fit on both sizes there.

| Scroll | 3 × 3 arc → sheet | 5 × 5 arc → sheet |
|---|---:|---:|
| PHerc0211 | 0.561 → 0.397 | 1.094 → 0.617 |
| PHerc0306B | 1.076 → 1.163 | 1.513 → 1.399 |
| PHerc0343 | 1.284 → 1.129 | 2.216 → 1.607 |
| PHerc0814 | 0.530 → 0.359 | 1.108 → 0.718 |
| **Equal scroll** | **0.863 → 0.762** | **1.483 → 1.085** |

The 2,045 small and 1,282 large patches have 18,405 and 32,050 hidden points respectively. Unscreened reversals went from 32 to 37 and from 60 to 72. No reversals remained in the passing sets of 1,612 and 731 patches. The corresponding passing error means went from 0.486 to 0.370 and 0.710 to 0.467. See the [full square comparison](results/squares.csv), including linear, natural cubic, thin-plate, biharmonic and one-direction controls. [Earlier development and reused specimens](results/previous-squares.csv) are separate.

## Computation

1. **Arc** uses three measured sites beyond each end of a run. Use second-order one-sided directions and a circular arc estimate for the tangent speed, then interpolate by cubic Hermite. Blend the directions by inverse squared run width. This represents the unconditional geometric core of [tifxyz-doctor 1.0.0](https://github.com/stephen-side/tifxyz-doctor/blob/9e431e55bbbcfa6d88897c293768fcf3e6b6dae4/tifxyz_doctor/heal.py#L121-L320) before its separate acceptance and cleanup logic. We have no comparative result for the complete product.
2. **Smooth** fits an order-three polyharmonic interpolant per XYZ component in normalized chart coordinates. The kernel is r⁴ log r with a polynomial through degree two. The correction is zero on every measured node.
3. **Sheet** refines the interpolant using target edge lengths interpolated between measured intervals. Local spacing noise reduces the weight. The objective penalizes edge-length residuals and the sum of squared pure and mixed second differences of the correction. Three Gauss–Newton steps with backtracking bound the work.
4. **Geometry checks** flag conflicting arc directions, implausible edge lengths, sharp bends, small areas and inconsistent triangle directions. The two diagonal choices are checked separately. Every output remains provisional.

The independent Codex calculation used different linear solves, operators and image decoding. It reproduced every patch statistic within 3 × 10⁻⁸ voxels and all guard decisions. Replacing the withheld coordinates by a large sentinel changed neither fitting nor screening in 126 interventions. The locks are dated local decision records. They were not externally preregistered.

## Earlier strip experiment

The optional strip path uses three columns on each bank and 11 rows of measured support. On five-column bands the mean errors went from 1.546 to 1.429 on PHerc0009B and 2.349 to 1.934 on PHerc0841. A wider eight-column stress test made PHerc0009B worse, 2.284 to 2.464. The output tool limits strips to two through five nodes across. The independent CT drift probe is excluded from production fitting. [Full strip results](results/strips.csv) · [Earlier plan](repair/LOCK.md).

These experiments do not address the eight-column PHercParis4 artifacts in [villa #2923](https://github.com/ScrollPrize/villa/issues/2923). If the original source coordinates exist, prefer them over any interpolation.
