// Moving between regions and links with the arrow keys.
/** The closest point in a direction, preferring one that lies straight ahead. */
export function neighbour(points: [number, number][], from: number, [dx, dy]: number[]): number {
  let best = -1, least = Infinity;
  points.forEach(([x, y], j) => {
    const a = x - points[from][0], b = y - points[from][1], along = a * dx + b * dy, aside = Math.abs(a * dy) + Math.abs(b * dx);
    if (j !== from && along > 0.5 && along + 2 * aside < least) { least = along + 2 * aside; best = j; }
  });
  return best;
}
