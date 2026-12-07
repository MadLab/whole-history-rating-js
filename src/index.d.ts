export interface Game {
  winner: string;
  loser: string;
  day: number;
}

export interface RatingDay {
  day: number;
  logStrength: number;
  elo: number;
  variance: number;
}

export interface FitResult {
  iterations: number;
  converged: boolean;
  maxGradient: number;
}

export class WholeHistoryRating {
  constructor(options?: {w2?: number; initialPriorWins?: number});
  addGame(game: Game): this;
  addGames(games: readonly Game[]): this;
  fit(options?: {maxIterations?: number; tolerance?: number}): FitResult;
  history(id: string): RatingDay[];
  predict(a: string, b: string, options?: {accountForUncertainty?: boolean; uncertaintySteps?: number}): number;
}
