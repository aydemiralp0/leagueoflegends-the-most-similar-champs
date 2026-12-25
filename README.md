# League of Legends Champion Similarity

Finds the League of Legends champions most similar to a given champion, using K-Nearest Neighbors (KNN) on their stats, playstyle ratings, class, role and positions. The notebook also includes a short exploratory analysis of the data. Its comments and text are in Turkish.

## Example

```
python similar_champions.py "Lee Sin"
```

```
    name herotype              role  distance
 Ambessa  Fighter Diver, Skirmisher     15.08
     Zed Assassin          Assassin     18.50
   Viego  Fighter        Skirmisher     27.28
  Rengar Assassin   Assassin, Diver     27.42
Xin Zhao  Fighter             Diver     27.83
```

A smaller distance means a more similar champion. Names are matched loosely, so `"Lee Sin"`, `"leesin"` and `"Kha'Zix"` all work, and a misspelled name returns suggestions. Use `-n` to change how many champions are listed.

From Python:

```python
import similar_champions as sc

df, feats, knn = sc.build_model()
sc.find_similar_champions('Lee Sin', df, feats, knn, n=5)
```

The notebook can also draw the result as a chart:

![Champions most similar to Zed](images/similar_Zed.png)

## Setup

Use Python 3.12. The pinned package versions may not install on newer Python versions.

```
git clone https://github.com/aydemiralp0/leagueoflegends-the-most-similar-champs.git
cd leagueoflegends-the-most-similar-champs
pip install -r requirements.txt
```

The dataset is already in the repository. To open the analysis, run `jupyter notebook code.ipynb`. To run the tests, run `python -m pytest`.

| File | Contents |
|---|---|
| `similar_champions.py` | Data preparation, model, recommendations and command line |
| `code.ipynb` | Exploratory analysis, evaluation and charts |
| `update_data.py` | Downloads the current champion data |
| `test_*.py` | Tests |

## How it works

1. **Data preparation:** parses the stats, fills missing values, and one-hot encodes class, resource, range type and damage type. Positions and roles are multi-label encoded.
2. **Scaling and weighting:** numeric features are standardized. Playstyle ratings, class and role count double, and positions count 1.5 times.
3. **KNN with Manhattan distance:** of the three metrics compared (cosine, Euclidean, Manhattan), Manhattan gave the best score.

A champion's alternate forms (Mega Gnar, Kled & Skaarl) are never recommended for that same champion.

### Evaluation

There is no ground truth for "similar", so two proxies are measured on the 5 nearest neighbors:

| Setting | Same primary class (`herotype`) | Same secondary class (`alttype`) |
|---|---|---|
| All weights equal | 0.758 | 0.497 |
| Final weights, without `role` | 0.769 | 0.538 |
| Final weights | 0.791 | 0.544 |

`herotype` is removed from the features when the first score is computed, and `alttype` is not used by the model at all.

The playstyle and position weights were checked on held-out champions: weights tuned on the rest did not beat the fixed ones (0.663 vs 0.668, averaged over both measures).

![Effect of feature weighting](images/knn_weight_comparison.png)

## Exploratory analysis

| Damage by difficulty | Damage by range type | Difficulty by position |
|---|---|---|
| ![Damage by difficulty](images/diff_damage.png) | ![Damage by range type](images/range_damage.png) | ![Difficulty by position](images/pos_diff.png) |

## Limitations

- The data is a snapshot from patch 26.24. Later champions and balance changes are only included after running `update_data.py`.
- The scores measure class similarity, not what players consider similar.
- The class and role weights are a design choice. These scores keep rising as class counts for more, so they cannot pick a sensible value.

## Data

`lolchamp.csv` uses material from [Module:ChampionData/data](https://wiki.leagueoflegends.com/en-us/Module:ChampionData/data) on the League of Legends Wiki, as last edited on 8 December 2026 (patch 26.24). The data was converted to CSV, and fields the project does not need were left out.

To update it after a new patch:

```
python update_data.py
```

The file is only replaced if the new data passes the checks. The scores above and the saved notebook results do not update by themselves, so run the notebook again afterwards.

## License

The code is released under the [MIT License](LICENSE). `lolchamp.csv` is not covered by it: like the wiki content it comes from, it is licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
