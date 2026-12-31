# Spatial embeddings

A spatial embedding is a numerical vector representing a geographic region. For example,
a region might have two cafés and one park, and another might have no cafés and one park.
We can represent those regions as the vectors `[2, 1]` and `[0, 1]`, respectively,
where the two coordinates correspond to counts of cafés and parks. A model can use these
vectors as input to predict some property of the regions, or compare them to find areas
with similar features.

An embedding need not be a pair of geographic coordinates. Longitude and latitude describe
*where* a region is; a spatial embedding describes selected properties of the region
(and, depending on the method, its neighbours). An embedding is not necessarily unique:
two different regions can have the same representation.

## From spatial data to vectors

In `srai`, the workflow consists of four components:

1. **Loader** – obtains spatial features, such as points of interest, buildings or transport
    stops. Features have geometries and attributes.
2. **Regionalizer** – divides the study area into regions, such as H3 cells or administrative
    boundaries. The regionalizer determines what each row of the resulting embedding represents.
3. **Joiner** – associates features with regions based on their spatial relationship. For
    example, `IntersectionJoiner` identifies every pair of intersecting geometries.
4. **Embedder** – aggregates or learns from those associated features to produce a numerical
    vector for each region.

A typical embedder produces a pandas DataFrame indexed by region ID. The columns are the
dimensions of the embedding, which can be directly interpretable counts or learned
representations. Join the result to the original region geometries by ID if you need to
visualize the embeddings on a map.

## Counting features: a small example

This example uses three artificial regions and four point features, so no API requests
or external datasets are needed. We create the regions and features directly rather than
using a loader or regionalizer.

```python
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, box

from srai.constants import FEATURES_INDEX, REGIONS_INDEX
from srai.embedders import CountEmbedder
from srai.joiners import IntersectionJoiner

regions = gpd.GeoDataFrame(
    geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)],
    index=pd.Index(["west", "central", "east"], name=REGIONS_INDEX),
    crs="EPSG:4326",
)
features = gpd.GeoDataFrame(
    {"category": ["cafe", "cafe", "park", "park"]},
    geometry=[Point(0.2, 0.2), Point(0.4, 0.4), Point(0.6, 0.6), Point(1.5, 0.5)],
    index=pd.Index(["a", "b", "c", "d"], name=FEATURES_INDEX),
    crs=regions.crs,
)

joint = IntersectionJoiner().transform(regions, features)
embeddings = CountEmbedder(
    expected_output_features=["category_cafe", "category_park", "category_school"],
).transform(regions, features, joint)

print(embeddings)
```

The resulting counts are:

| region_id | category_cafe | category_park | category_school |
| --- | ---: | ---: | ---: |
| west | 2 | 1 | 0 |
| central | 0 | 1 | 0 |
| east | 0 | 0 | 0 |

Notice that the empty east region still has a row, and the school column is present despite
having no matching features. Specifying `expected_output_features` gives a consistent set
and order of columns when embedding separate areas that may have different observed
feature categories.

In this example, a zero indicates that no matching feature was present in the input data.
It does not establish that a real place has no such amenity: the underlying spatial dataset
may be incomplete. Also, `IntersectionJoiner` permits a feature to match more than one
region when it intersects multiple geometries. Choose the join rule and region boundaries
to suit the task, rather than interpreting every row as a count of geographically
exclusive objects.

## Choosing an embedding method

Start with `CountEmbedder` for an interpretable baseline. It needs no training, and its
dimensions are named feature counts. Raw counts can reflect region size and data coverage
as much as differences in the underlying environment.

`ContextualCountEmbedder` incorporates counts from nearby regions using a neighbourhood
definition, so it can distinguish areas whose local counts are alike but whose surroundings
differ. You choose the neighbourhood distance and aggregation function.

Learned embedders such as `Hex2VecEmbedder` and `GeoVexEmbedder` learn representations
from spatial features using a training step. Other learned methods are specialized for
transport information, such as `GTFS2VecEmbedder` for public transit and
`Highway2VecEmbedder` for road networks. They can capture patterns that simple counts
do not, but individual embedding dimensions may be harder to interpret. Their fitting and
input requirements vary; see the [embedder examples](../examples/embedders/README.md)
for the API of each method and optional dependencies.

## Using embeddings in machine learning

For a downstream regression or classification task, align the target values with the
embedding rows by region ID. If comparing separate areas, use consistent feature
definitions and regionalization settings. For a learned embedding, use the same fitted
model where compatible vector spaces are required; independently trained models are not
guaranteed to produce comparable dimensions.

Neighbouring regions may be highly correlated. A random train/test split can put adjacent
regions in both sets and overestimate performance on new locations. When evaluating
generalization to unseen areas, consider spatially separated splits and fit train-dependent
preprocessing on training data only.

For more complete examples, see:

- [CountEmbedder notebook](../examples/embedders/count_embedder.ipynb) for counts using real data.
- [Predicting bicycle-sharing stations](../examples/use_cases/simple_machine_learning_with_overture_maps_data.ipynb)
  for an end-to-end downstream prediction.
- [Spatial dataset splitting](../examples/use_cases/spatial_splitting.ipynb) for train,
  validation and test splits of geospatial data.
