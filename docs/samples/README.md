# Sample images

One photo per class, to try the app: open https://waste-classifier-mlops.onrender.com and drop one in,
or

```bash
curl -F "file=@docs/samples/glass.jpg" https://waste-classifier-mlops.onrender.com/predict
```

(The free Render instance sleeps after 15 minutes without traffic; the first request can take about a
minute while it wakes up and loads the model.)

All nine are from the **held-out eval split**, so the model never saw them during training. Production
(`waste-classifier` v2) classifies each of them correctly:

| File | Class | Bin | Confidence (v2) |
|---|---|---|---|
| `cardboard.jpg` | Cardboard | recycling | 1.00 |
| `food-organics.jpg` | Food Organics | compost | 1.00 |
| `glass.jpg` | Glass | recycling | 1.00 |
| `metal.jpg` | Metal | recycling | 1.00 |
| `miscellaneous-trash.jpg` | Miscellaneous Trash | landfill | 1.00 |
| `paper.jpg` | Paper | recycling | 1.00 |
| `plastic.jpg` | Plastic | recycling | 1.00 |
| `textile-trash.jpg` | Textile Trash | landfill | 1.00 |
| `vegetation.jpg` | Vegetation | compost | 1.00 |

They were chosen from the first three eval images of each class, of which the model got 24 of 27 right.
The three misses were look-alike materials (cardboard → plastic, glass → plastic, textile → cardboard);
per-class scores are in [ml/README_experiments.md](../../ml/README_experiments.md).

**Source and license:** RealWaste, UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/908/realwaste), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Single, S., Iranmanesh, S., & Raad, R. (2023). Files renamed, otherwise unmodified. The dataset itself
is versioned with DVC (see [ml/README_data.md](../../ml/README_data.md)); only these nine images are in Git.
