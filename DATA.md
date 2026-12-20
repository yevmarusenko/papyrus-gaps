# Data, attribution and licensing

**Source citation.** Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge. [Official data guide and credits](https://scrollprize.org/data#how-to-cite).

Source data are from the newer Vesuvius Challenge public [open-data collection](https://github.com/ScrollPrize/open-data). The [collection license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) is [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). Observe any asset-specific terms. This release is for noncommercial research and conservation.

The MIT license covers the original code. It does not relicense any scan, surface, measurement, source metadata, data-derived chart or example. Derived research materials in this repository are provided under CC BY-NC 4.0, including the plates in `figures`, data embedded in the offline reader, and the results and geometry tables. The reusable viewer source is in `repair/reader.html` and `repair/viewer.py`.

## Processing and source inventory

The repository contains small comparison views, numerical results and retrieval instructions. Native source volumes and coordinate TIFFs are excluded. Crops use native units. The XY views are contrast-windowed and annotated. The flattened views are sampled on a grid of triangles. The hatch identifies triangles incident on missing points. Some test sites are deliberately masked. All repairs are hypotheses. No ink readings are claimed.

| Source group | Pinned inventory | Purpose |
|---|---|---|
| PHerc0139, PHerc0009B, PHerc0841 | [Geometry and 24 native chunks](data/manifest.json) | Earlier samples A and B of each specimen. PHerc0009B is a fragment. |
| PHerc0139 segment 20250108000000 | [30 additional chunks](holes/sources.json) | Two natural 3 × 3 gaps starting at (134,72) and (270,245). |
| PHerc0211, PHerc0306B, PHerc0343, PHerc0814 | [Four additional meshes](additional/manifest.json) | Fixed-size square masking test. |
| PHerc0139, PHerc0800, PHerc0814, PHerc0841, PHerc1447 | [Inventory](actual-coverage/inventory.json), [coordinates](actual-coverage/sources.json), [sidecars](actual-coverage/sidecars.json) | 54 additional charts. [Survey](actual-coverage/summary.csv) and [actual locations](actual-coverage/gaps.csv). |
| PHerc1447 | [24 comparison chunks](focus/chunks.json) | Segments 20250703025628 and 20250702235910 at (178,108) and (34,92). |

For relative keys, the source prefix is `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/`. The supplied scripts use only these public sources. Volume axis order is ZYX. TIFXYZ positions are XYZ. The shapes and grid scale must refer to the matching native volume.

The four-scroll set used the four largest eligible leading components by byte size on newer 2025 scans among the candidate charts at a nominal pitch of 20 voxels. Selection preceded coordinate inspection. The 54-chart extension used five available specimen groups after excluding prior chart identifiers. All qualifying charts of PHerc0800, PHerc0841 and PHerc1447 were taken. To limit data volume the two larger groups, PHerc0139 and PHerc0814, used alternating lexically ordered eligible keys. This is a bounded sample of existing meshes. Generalization to unrelated chart-generation methods or a different pitch is untested.

Independent work by Yev Marusenko with OpenAI Codex. No endorsement from the data creators is implied.
