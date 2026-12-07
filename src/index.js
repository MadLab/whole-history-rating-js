const eloScale = 400 / Math.LN10;
const hessianDamping = 1;

function probability(delta) {
  const odds = Math.exp(-Math.abs(delta));
  return delta >= 0 ? 1 / (1 + odds) : odds / (1 + odds);
}

function positiveNumber(value, label) {
  if (!Number.isFinite(value) || value <= 0) throw new RangeError(`${label} must be finite and positive`);
}

function positiveInteger(value, label) {
  if (!Number.isSafeInteger(value) || value < 1) throw new RangeError(`${label} must be a positive safe integer`);
}

function validatePlayer(id) {
  if (typeof id !== "string" || !id.length) throw new TypeError("Player IDs must be nonempty strings");
}

function validatePair(a, b) {
  validatePlayer(a);
  validatePlayer(b);
  if (a === b) throw new RangeError("A player cannot play itself");
}

function validateGame(game) {
  if (!game || typeof game !== "object") throw new TypeError("Each game needs a winner, loser, and day");
  if ("draw" in game || "weight" in game || "handicap" in game) {
    throw new TypeError("Games must be decisive, unweighted, and played without handicap");
  }
  validatePair(game.winner, game.loser);
  if (!Number.isSafeInteger(game.day)) throw new RangeError("Game day must be a safe integer");
}

// Find or insert the shared rating state for a player's results on one day.
function ratingDay(player, day) {
  const existing = player.byDay.get(day);
  if (existing) return existing;
  const days = player.days;
  let start = 0;
  let end = days.length;
  while (start < end) {
    const midpoint = start + Math.floor((end - start) / 2);
    if (days[midpoint].day < day) start = midpoint + 1;
    else end = midpoint;
  }
  const logStrength = days[Math.max(0, start - 1)]?.logStrength ?? 0;
  const state = {day, logStrength, variance: 0, wins: 0, opponents: []};
  days.splice(start, 0, state);
  player.byDay.set(day, state);
  return state;
}

// One player's conditional gradient and negative Hessian are tridiagonal.
// Opponent strengths are held fixed for this player's Newton step.
function equations(days, driftVariance, priorWins) {
  const gradient = new Float64Array(days.length);
  const diagonal = new Float64Array(days.length);
  const offDiagonal = new Float64Array(days.length - 1);
  for (let i = 0; i < days.length; i++) {
    const day = days[i];
    let slope = day.wins;
    let curvature = hessianDamping;
    for (const opponent of day.opponents) {
      const win = probability(day.logStrength - opponent.logStrength);
      slope -= win;
      curvature += win * (1 - win);
    }
    gradient[i] = slope;
    diagonal[i] = curvature;
    if (i > 0) {
      const previous = days[i - 1];
      const precision = 1 / ((day.day - previous.day) * driftVariance);
      if (!Number.isFinite(precision) || precision <= 0) throw new RangeError("The day span and w2 produce an unstable drift prior");
      const drift = (day.logStrength - previous.logStrength) * precision;
      gradient[i] -= drift;
      gradient[i - 1] += drift;
      diagonal[i] += precision;
      diagonal[i - 1] += precision;
      offDiagonal[i - 1] = -precision;
    }
  }
  const first = probability(days[0].logStrength);
  gradient[0] += priorWins * (1 - 2 * first);
  diagonal[0] += 2 * priorWins * first * (1 - first);
  return {gradient, diagonal, offDiagonal};
}

// In-place LDLᵀ factorization. Diagonal becomes D and offDiagonal becomes L's subdiagonal.
function factor(diagonal, offDiagonal) {
  for (let i = 0; i < diagonal.length; i++) {
    if (i > 0) {
      const original = offDiagonal[i - 1];
      const multiplier = original / diagonal[i - 1];
      diagonal[i] -= multiplier * original;
      offDiagonal[i - 1] = multiplier;
    }
    if (!Number.isFinite(diagonal[i]) || diagonal[i] <= 0) throw new RangeError("The rating fit is numerically unstable");
  }
}

function newtonStep(days, driftVariance, priorWins) {
  const {gradient, diagonal, offDiagonal} = equations(days, driftVariance, priorWins);
  factor(diagonal, offDiagonal);
  for (let i = 1; i < gradient.length; i++) gradient[i] -= offDiagonal[i - 1] * gradient[i - 1];
  for (let i = gradient.length - 1; i >= 0; i--) {
    gradient[i] /= diagonal[i];
    if (i < gradient.length - 1) gradient[i] -= offDiagonal[i] * gradient[i + 1];
    if (!Number.isFinite(days[i].logStrength + gradient[i])) throw new RangeError("The rating fit is numerically unstable");
  }
  for (let i = 0; i < gradient.length; i++) days[i].logStrength += gradient[i];
}

function updateVariances(days, driftVariance, priorWins) {
  const {diagonal, offDiagonal} = equations(days, driftVariance, priorWins);
  factor(diagonal, offDiagonal);
  // Diagonal of inv(LDLᵀ) using the backward recursion, without a dense inverse.
  for (let i = diagonal.length - 1; i >= 0; i--) {
    const laterVariance = i < diagonal.length - 1 ? offDiagonal[i] ** 2 * days[i + 1].variance : 0;
    days[i].variance = 1 / diagonal[i] + laterVariance;
  }
}

export class WholeHistoryRating {
  #players = new Map();
  #driftVariance;
  #priorWins;
  #dirty = false;

  constructor({w2 = 300, initialPriorWins = 0.5} = {}) {
    positiveNumber(w2, "w2");
    positiveNumber(initialPriorWins, "initialPriorWins");
    this.#driftVariance = (Math.sqrt(w2) / eloScale) ** 2;
    positiveNumber(this.#driftVariance, "The natural-unit drift variance");
    this.#priorWins = initialPriorWins;
  }

  #player(id) {
    if (!this.#players.has(id)) this.#players.set(id, {days: [], byDay: new Map()});
    return this.#players.get(id);
  }

  #record({winner, loser, day}) {
    // Match Python's update order when decisive pairs are encoded winner first.
    const lost = ratingDay(this.#player(loser), day);
    const won = ratingDay(this.#player(winner), day);
    won.opponents.push(lost);
    lost.opponents.push(won);
    won.wins++;
    this.#dirty = true;
  }

  addGame(game) {
    validateGame(game);
    this.#record(game);
    return this;
  }

  addGames(games) {
    if (!Array.isArray(games)) throw new TypeError("Games must be an array");
    for (const game of games) validateGame(game);
    for (const game of games) this.#record(game);
    return this;
  }

  #gradientNorm() {
    let norm = 0;
    for (const {days} of this.#players.values()) {
      const {gradient} = equations(days, this.#driftVariance, this.#priorWins);
      for (const value of gradient) norm = Math.max(norm, Math.abs(value));
    }
    if (!Number.isFinite(norm)) throw new RangeError("The rating fit is numerically unstable");
    return norm;
  }

  fit({maxIterations = 100, tolerance = 1e-3} = {}) {
    positiveInteger(maxIterations, "maxIterations");
    positiveNumber(tolerance, "tolerance");
    this.#dirty = true;
    let iterations = 0;
    let maxGradient = this.#gradientNorm();
    while (iterations < maxIterations && maxGradient >= tolerance) {
      const nextCheck = Math.min(maxIterations, iterations + 5);
      while (iterations < nextCheck) {
        for (const {days} of this.#players.values()) newtonStep(days, this.#driftVariance, this.#priorWins);
        iterations++;
      }
      maxGradient = this.#gradientNorm();
    }
    for (const {days} of this.#players.values()) updateVariances(days, this.#driftVariance, this.#priorWins);
    this.#dirty = false;
    return {iterations, converged: maxGradient < tolerance, maxGradient};
  }

  #requireFit() {
    if (this.#dirty) throw new Error("Fit the model after adding results before reading ratings or predictions");
  }

  history(id) {
    validatePlayer(id);
    this.#requireFit();
    return (this.#players.get(id)?.days ?? []).map(({day, logStrength, variance}) => ({
      day, logStrength, elo: logStrength * eloScale, variance,
    }));
  }

  predict(a, b, {accountForUncertainty = false, uncertaintySteps = 4} = {}) {
    validatePair(a, b);
    this.#requireFit();
    const left = this.#players.get(a)?.days.at(-1);
    const right = this.#players.get(b)?.days.at(-1);
    const delta = (left?.logStrength ?? 0) - (right?.logStrength ?? 0);
    if (!accountForUncertainty) return probability(delta);
    positiveInteger(uncertaintySteps, "uncertaintySteps");
    const sigma = Math.sqrt((left?.variance ?? 0) + (right?.variance ?? 0));
    if (sigma === 0) return probability(delta);
    // Beyond 80 half-standard-deviation steps the numerical weights are zero.
    const steps = Math.min(uncertaintySteps, 80);
    let weightSum = 0;
    let prediction = 0;
    for (let i = -steps; i <= steps; i++) {
      const offset = i / 2;
      const weight = Math.exp(-(offset ** 2) / 2);
      weightSum += weight;
      prediction += weight * probability(delta + sigma * offset);
    }
    return prediction / weightSum;
  }
}
