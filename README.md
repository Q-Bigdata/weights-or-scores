# Weights or Scores?

This code checks a four-channel allocation and reproduces analyses of first replies and reported reasons for a change of view. The empirical unit is a matched discussion. The reported reasons are text labels. They do not identify changes in latent beliefs.

## Run

The boundary checks use only the Python standard library. Use Python 3.13.5 for the numerical analysis. From the repository root, run

```sh
python theory.py
python -m pip install -r requirements.txt
python paired.py PATH_TO_DATA
python replicate.py --data PATH_TO_DATA --out results
```

`theory.py` prints maximum allocation error, a score-adoption error check, and examples with unequal effective weights, zero weights and higher-order interactions. These checks cover finite examples.

`paired.py` needs the frozen `data` directory. It prints JSON with paired likelihood fits, discordant counts, reported shares and joint bootstrap comparisons. Model terms list the odds ratio, lower and upper 95% Wald limits and two-sided p-value. The six agreement entries are winner, control and their difference for raw agreement, then the same three for Cohen's kappa. The joint resampling seed is 60226. The unit is one discussion. Models for repeated accounts and the timing restriction are sensitivity checks.

`replicate.py` needs a fresh output directory. It runs the study's numerical examples, tables, agreement and four empirical figures in order. The analysis uses the frozen codes and draws 5,000 bootstrap replicates with seeds 5000 and 5001. For speed, bootstrap kappa uses category counts on the same draws. The output subdirectories are `theory`, `tables_rev2`, `latex_tables` and `figures`. The conceptual schematic is separate.

The word-count sensitivity models compare integer cross-products and exclude exact ties at each cutoff. The threshold of 2 includes 318 pairs. The numerical keys in `paired.py` use these comparisons. Only its diagnostic `frozen_` keys show the earlier floating-point filter.

## Analysis populations

- The matched first-reply model uses 498 discussions. The all-replies random benchmark uses 477. A separate sensitivity check omits the five moderation messages recorded in `automoderator_exclusions.csv`.
- Reported-channel frequencies use the 425 classifiable OP comments. For reply-to-explanation links, `path_exclusions.csv` identifies five comments outside the winning path and direct replies to its challenger. There are 493 linked comments, 421 classifiable. Of these, 403 have an unmatched reply and 331 have a matched reply preceding the selected OP comment. The two exclusion files contain one `pair` column each in the study data.
- The agreement gaps in the text and the timing check come from `paired.py` under `paired.matched` and `paired.pre`. The last entry of each `estimate` is the kappa gap. Its interval is the last pair in `ci`. The plot uses marginal intervals from the table script.

To verify coded-item hashes and generate the illustrative examples, also supply the local corpus archive

```sh
python replicate.py --data PATH_TO_DATA --corpus winning-args-corpus.zip --out results_private
```

This option reconstructs text for specified identifiers. Keep all outputs including `texts`, quotations, and example tables private. The scripts do not select a new random sample, request model predictions, validate codes against human judgments or contact a network service.

## Data sources and availability

- We use the [Winning Arguments corpus from ConvoKit](https://convokit.cornell.edu/documentation/winning.html) by Tan and colleagues. The archive `winning-args-corpus.zip` is not redistributed in this repository. Its SHA-256 digest is `ea9a4b14c3a7ab5216091433883c2476484d7cc251f63cefa926998be93d091e`.
- The study's frozen identifiers, feature tables, item maps, coding records and earlier coding version belong to the separate replication package for review. Authorized reviewers use its `replication_package/data` directory as `PATH_TO_DATA`. The raw corpus alone cannot reconstruct these labels. Any public deposit of eligible derived records belongs in a dedicated data archive. No public data DOI is claimed here.
- Confidential coding sheets, answer keys and returned judgments are outside this distribution. The code license covers no third-party content.

## License

MIT. See [LICENSE](LICENSE).
