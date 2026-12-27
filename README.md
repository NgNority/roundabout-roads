# Road files for Canada

One small file of public roads for each city, town and district in Canada, rebuilt once a month. They are published at <https://ngnority.github.io/roundabout-roads/index.json>, and [builds.md](builds.md) lists each build.

`index.json` names the list of places, and the list names each place's file. The files are gzipped JSON. Each road is split into blocks at its intersections, with its name, class, length, direction and shape.

| File | What it is |
| --- | --- |
| `build_canada.py`, `build_town.py` | Make the files from public map data. No account or key is needed |
| `publish.py` | Compares a build with the published one, and holds back places that changed too much |
| `.github/workflows/road-files.yml` | Runs both every month |

The scripts are copies. They are maintained in another repository, so changes made here are overwritten.

## Licences

The road files are a database derived from [OpenStreetMap](https://www.openstreetmap.org/copyright) data, by way of the [Overture Maps Foundation](https://overturemaps.org), and are available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). © OpenStreetMap contributors, Overture Maps Foundation.

Boundaries are adapted from Statistics Canada, Census Subdivision Boundary File, 2025, under the [Statistics Canada Open Licence](https://www.statcan.gc.ca/en/reference/licence). This does not constitute an endorsement by Statistics Canada of this product.
