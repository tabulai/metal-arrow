# Aviation fixture data notices

`airports.csv` and `routes.csv` contain information from the
[OpenFlights Airport and Route Databases](https://openflights.org/data.php),
made available under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
The derived CSV databases are distributed under that same license. Individual
contents are covered by the
[Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).
The complete ODbL text is included in `ODbL-1.0.txt`. These data-specific terms
apply to the datasets, independently of the repository's software license.

Changes made for this fixture: selected nine named European countries and a
fixed geographic rectangle; selected routes linking retained airports; projected
columns; retained original row numbers; normalized missing IATA/ICAO codes to
empty CSV fields. The complete derived databases, transformation program,
source URLs, source hashes and subset hashes are provided in this directory.
Published airport identifiers, coordinates, text and route relationships were
not invented, replicated, randomized or corrected.

OpenFlights credits OurAirports/DAFIF for airport data and Airline Route Mapper
for route data. The route snapshot is historical: upstream stopped updates in
June 2014. Data are supplied without warranties and are unsuitable for navigation.

`countries.geojson` is derived from Natural Earth Admin 0 Countries 1:50m,
version 5.1.1. [Natural Earth dedicates its raster and vector data to the public
domain](https://www.naturalearthdata.com/about/terms-of-use/). Made with Natural
Earth; primary authors Tom Patterson, Nathaniel Vaughn Kelso and contributors.
Changes: selected nine countries and retained their European polygon components,
projected attributes and encoded GeoJSON. Retained rings were neither simplified
nor clipped. Natural Earth's generalized boundaries are used for reproducible
software testing, not navigation or authoritative territorial classification.
