import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {WholeHistoryRating} from "../src/index.js";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/python-3.7.1.json", import.meta.url)));
const strictFit = {tolerance: fixture.fitTolerance, maxIterations: 5000};

function close(actual, expected, tolerance = 1e-8) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `Expected ${actual} to be within ${tolerance} of ${expected}`);
}

function asGame({left, right, winner, day}) {
  return {winner, loser: left === winner ? right : left, day};
}

for (const example of fixture.cases) {
  test(`matches the Python reference for ${example.name}`, () => {
    const model = new WholeHistoryRating(fixture.options).addGames(example.games.map(asGame));
    assert.equal(model.fit(strictFit).converged, true);
    for (const [player, expectedDays] of Object.entries(example.ratings)) {
      const actualDays = model.history(player);
      assert.deepEqual(actualDays.map(({day}) => day), expectedDays.map(({day}) => day));
      for (const [i, actual] of actualDays.entries()) {
        const expected = expectedDays[i];
        close(actual.elo, expected.elo, 1e-5);
        close(actual.logStrength, expected.naturalRating);
        close(actual.variance, expected.variance);
      }
    }
    for (const {left, right, point, uncertaintyIntegrated} of example.probabilities) {
      close(model.predict(left, right), point);
      close(model.predict(left, right, {accountForUncertainty: true}), uncertaintyIntegrated);
    }
  });
}

test("one capped sweep matches Python's winner-first game encoding", () => {
  const game = {winner: "Winner", loser: "Loser", day: 4};
  const models = [new WholeHistoryRating().addGame(game), new WholeHistoryRating().addGames([game])];
  // Python 3.7.1: create_game("Winner", "Loser", "B", 4, 0), then iterate(1).
  for (const model of models) {
    const fit = model.fit({maxIterations: 1, tolerance: 1e-10});
    assert.equal(fit.iterations, 1);
    assert.equal(fit.converged, false);
    close(model.history("Loser")[0].logStrength, -0.3333333333333333, 1e-14);
    close(model.history("Winner")[0].logStrength, 0.27955717958537246, 1e-14);
    close(model.predict("Winner", "Loser"), 0.6485998848554522, 1e-14);
  }
});

test("backfilling games with a warm start agrees with a fresh chronological fit", () => {
  const early = {winner: "c", loser: "a", day: -9};
  const middle = {winner: "a", loser: "c", day: 2};
  const late = {winner: "a", loser: "b", day: 44};
  const warm = new WholeHistoryRating({w2: 70, initialPriorWins: 1}).addGame(late);
  const cold = new WholeHistoryRating({w2: 70, initialPriorWins: 1}).addGames([early, middle, late]);
  assert.equal(warm.fit(strictFit).converged, true);
  warm.addGames([middle, early]);
  assert.equal(warm.fit(strictFit).converged, true);
  assert.equal(cold.fit(strictFit).converged, true);
  const warmHistory = warm.history("a");
  warmHistory[0].elo = Infinity;
  assert.deepEqual(warm.history("a").map(({day}) => day), [-9, 2, 44]);
  for (const [i, point] of warm.history("a").entries()) close(point.elo, cold.history("a")[i].elo, 1e-5);
  close(warm.predict("a", "b"), cold.predict("a", "b"));
});

test("a failed batch leaves the fitted state intact and new games require a fit", () => {
  const game = {winner: "a", loser: "b", day: 0};
  const model = new WholeHistoryRating();
  assert.equal(model.predict("a", "b"), 0.5);
  assert.throws(() => model.addGames([game, {...game, day: 0.5}]), /safe integer/);
  for (const key of ["draw", "weight", "handicap"]) {
    assert.throws(() => model.addGame({...game, [key]: 1}), /decisive/);
  }
  assert.deepEqual(model.history("a"), []);
  model.addGame(game);
  assert.throws(() => model.predict("a", "b"), /Fit the model/);
  assert.throws(() => model.history("a"), /Fit the model/);
  assert.equal(model.fit({maxIterations: 1, tolerance: 1e-10}).converged, false);
  assert.equal(model.fit(strictFit).converged, true);
  assert.ok(model.predict("a", "b") > 0.5);
  assert.deepEqual(model.history("unknown"), []);
});
