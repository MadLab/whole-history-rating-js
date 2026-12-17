# Whole-History Rating in JavaScript

A dependency-free JavaScript implementation of Rémi Coulom's Whole-History Rating for dated head-to-head results. It fits a strength for each player on each day they played. A player's strength can change over time, and the fit uses the full history of games you give it.

[npm package](https://www.npmjs.com/package/@madlab/whole-history-rating-js) · [Changelog](https://github.com/MadLab/whole-history-rating-js/blob/main/CHANGELOG.md)

## Install

```sh
npm install @madlab/whole-history-rating-js
```

Use `import {WholeHistoryRating} from "@madlab/whole-history-rating-js"` in Node.js 20+ or a browser bundler. For a browser page without a bundler, serve `src/index.js` as a module and import it from its URL.

```js
import {WholeHistoryRating} from "@madlab/whole-history-rating-js";

const rating = new WholeHistoryRating();
rating.addGames([
  {winner: "Ana", loser: "Lee", day: 0},
  {winner: "Lee", loser: "Sam", day: 0},
  {winner: "Ana", loser: "Sam", day: 7},
]);

const fit = rating.fit({maxIterations: 300});
console.log(fit.converged);
console.log(rating.predict("Ana", "Lee"));
console.log(rating.history("Ana"));
```

The fit estimates a **78.5%** chance that Ana beats Lee. Her fitted rating is about 224.9 on day 0 and 225.7 on day 7. Both estimates use all three games, including the one on day 7.

## API

| Method | Behavior |
| --- | --- |
| `new WholeHistoryRating({w2, initialPriorWins})` | `w2` is drift variance in Elo squared per day (default 300). `initialPriorWins` is the weight of each of a virtual win and loss against a neutral player on each player's first observed day (default 0.5). |
| `addGame({winner, loser, day})`, `addGames(games)` | Add decisive, unweighted games between distinct, nonempty string IDs. Use integer day indices relative to any fixed epoch. Multiple results on the same day share a player rating. Results can be added in any order. |
| `fit({maxIterations, tolerance})` | Refit all available player-day strengths, starting with the current estimates. Returns `{iterations, converged, maxGradient}`. Defaults are 100 sweeps and a maximum absolute gradient below 0.001. If the fit hits the iteration cap, you can run more sweeps by calling `fit` again. |
| `history(id)` | Return copies of a player's fitted states sorted by day. Each state has `day`, `elo`, `logStrength`, and conditional `variance` in squared log-strength units. Unknown players have empty histories. |
| `predict(a, b, {accountForUncertainty, uncertaintySteps})` | Return the estimated probability that `a` beats `b`, using the latest fitted state for each player. It starts an unseen player at neutral strength with zero fitted variance. Setting `accountForUncertainty` to `true` integrates the probability over the estimated strength difference with Gaussian quadrature. `uncertaintySteps` defaults to 4. |

Call `fit` after adding games before reading ratings or making predictions. Independent groups of players have separate neutral anchors. A comparison across groups with no shared opponents can return a probability, but the data provides no direct or indirect matchup evidence between those groups.

This version supports decisive games between individuals on integer days. Draws, weights, handicap, teams, and arbitrary-date forecasts are outside this API. If you derive head-to-head games from a race field, the pair-selection and weighting policy affects the effective evidence and belongs in your application.

## Forecasting and backtesting

The fit can revise old ratings when new results arrive. For each date in a backtest, fit only the games from earlier dates, predict every contest on that date, then record that day's results. This keeps results from the forecast date and later out of the fit.

```js
const model = new WholeHistoryRating();
for (const {games, pairings} of daysInChronologicalOrder) {
  const fit = model.fit({maxIterations: 300});
  const probabilities = pairings.map(([a, b]) => model.predict(a, b));
  reportForecasts(probabilities, fit);
  model.addGames(games);
}
```

Point forecasts use the Bradley–Terry logistic probability for the difference in natural log strength. The fit places a Gaussian prior on changes in strength between days and updates one player's timeline at a time with a tridiagonal Newton solve. The default prior, Hessian damping of 1, and optional uncertainty integration follow the Python reference. Conditional variances hold opponent strengths fixed and the uncertainty adjustment treats the two estimates as independent. The forecast uses the last observed player-day variance without adding drift to a future date.

## References and tests

- [Rémi Coulom's Whole-History Rating paper](https://www.remi-coulom.fr/WHR/) and [original MIT-licensed implementation](https://github.com/Remi-Coulom/WHR/tree/93303becb60770bb909cafb76349510f0ed670bf).
- [Python whole-history-rating 3.7.1](https://github.com/pfmonville/whole_history_rating/tree/83ea2af052818facd8444d57c13d47f776487971), the reference for the neutral, decisive-match fit and predictions.

Run `npm test` to check the implementation against synthetic fixtures generated independently with the pinned Python reference and NumPy. Both upstream MIT notices are in [LICENSES](LICENSES).

To reproduce intermediate fits with the Python reference, submit the games in the same order and give Python the winner as the first player for every game. The solver updates each player's timeline sequentially, so update order can affect a fit that stops before convergence.

To regenerate the fixtures in a Python 3.12 environment:

```sh
python -m pip install whole-history-rating==3.7.1 numpy==2.3.5
python test/fixtures/generate.py > test/fixtures/python-3.7.1.json
```

## Related projects

- [RaceRank Lab](https://madlab.github.io/RaceRank-Lab/?study=rowing#results) compares Whole-History Rating with other models on rowing results.
- [KickScore](https://github.com/MadLab/kickscore-js) estimates how skill changes over time using a Gaussian process.
- [SpringRank](https://github.com/MadLab/springrank-js) fits one set of scores to a network of comparisons.

---

JavaScript implementation by [Robert Gentel](https://madlab.com/is/robertgentel) with support from [MadLab](https://madlab.com). [MIT license](LICENSE)
