// Shared radar-terrain geometry: the SEMANTIC core used by both the contour
// map viewer (clusters.js, port 9002) and the cabin's radar HUD overlay
// (app.js, port 9001). Keeping grid building, gap filling, corner draping,
// contour extraction and hazard-region detection in ONE module means the two
// views can never drift apart - only the styling differs per page.
//
// World frame everywhere: x forward, y left, z up (metres).
// three.js frame: y up, right-handed. (x, y, z) -> (-y, z, -x).
import * as THREE from "three";

export function toScene(x, y, z) {
  return new THREE.Vector3(-y, z, -x);
}

// cells: [[x_center, y_center, ground_z, category], ...] from a terrain
// snapshot; ages: optional parallel list of seconds-since-first-seen; seen:
// optional parallel list of seconds since the cell last received a return.
// Returns a Map keyed "i,j" -> {z, category, age, seen, synthetic} with small
// occlusion-shadow gaps (<= ~2 cells) draped by interpolated neutral cells;
// the true coverage frontier stays open and honest.
export function buildGrid(cells, cellSize, ages = null, seen = null) {
  const grid = new Map();
  cells.forEach(([x, y, z, category], index) => {
    const i = Math.round(x / cellSize - 0.5);
    const j = Math.round(y / cellSize - 0.5);
    grid.set(`${i},${j}`, { z, category, age: ages ? ages[index] : null,
                            seen: seen ? seen[index] : null });
  });
  for (let pass = 0; pass < 2; pass++) {
    const additions = [];
    for (const key of grid.keys()) {
      const [i, j] = key.split(",").map(Number);
      for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const gi = i + di, gj = j + dj;
        const gapKey = `${gi},${gj}`;
        if (grid.has(gapKey)) continue;
        let sum = 0, count = 0;
        for (const [ai, aj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const neighbor = grid.get(`${gi + ai},${gj + aj}`);
          if (neighbor) { sum += neighbor.z; count += 1; }
        }
        if (count >= 3) additions.push([gapKey, sum / count]);
      }
    }
    for (const [key, z] of additions) {
      if (!grid.has(key)) grid.set(key, { z, category: 0, age: null, synthetic: true });
    }
  }
  let zMin = Infinity, zMax = -Infinity;
  for (const { z } of grid.values()) {
    if (z < zMin) zMin = z;
    if (z > zMax) zMax = z;
  }
  return { grid, zMin, zMax, zSpan: Math.max(zMax - zMin, 1e-6) };
}

// Corner height = average ground of the up-to-4 cells touching that corner,
// draping the cells into one continuous surface instead of floating quads.
export function cornerHeight(grid, ci, cj) {
  let sum = 0, count = 0;
  for (const [di, dj] of [[-1, -1], [-1, 0], [0, -1], [0, 0]]) {
    const neighbor = grid.get(`${ci + di},${cj + dj}`);
    if (neighbor) { sum += neighbor.z; count += 1; }
  }
  return count ? sum / count : 0;
}

// Drape all cells into one vertex-colored triangle soup.
// colorFor(cell, cornerZNorm) -> [r, g, b] is the page's styling hook;
// it receives the grid cell entry and the corner's normalized elevation.
// Returns scene-space positions/colors plus world-space triangles for
// contour extraction.
export function drapeCells(grid, cellSize, colorFor, liftM = 0.15) {
  const positions = [];
  const colors = [];
  const worldTriangles = [];
  for (const [key, entry] of grid) {
    const [i, j] = key.split(",").map(Number);
    const corner = (ci, cj) => {
      const z = cornerHeight(grid, ci, cj);
      return { z, p: toScene(ci * cellSize, cj * cellSize, z + liftM),
               world: [ci * cellSize, cj * cellSize, z] };
    };
    const c00 = corner(i, j), c10 = corner(i + 1, j);
    const c01 = corner(i, j + 1), c11 = corner(i + 1, j + 1);
    for (const v of [c00, c10, c11, c00, c11, c01]) {
      positions.push(v.p.x, v.p.y, v.p.z);
      colors.push(...colorFor(entry, v.z));
    }
    worldTriangles.push([c00.world, c10.world, c11.world],
                        [c00.world, c11.world, c01.world]);
  }
  return { positions, colors, worldTriangles };
}

// Topographic contour lines over the draped terrain: marching-triangles
// iso-lines every minorM metres, bold every majorM. Returns flat scene-space
// segment arrays plus midpoints of major segments (for elevation labels).
export function contourSegments(worldTriangles, zMin,
                                { minorM = 2.0, majorM = 8.0, liftM = 0.35 } = {}) {
  const minor = [];
  const major = [];
  const majorMidpoints = [];
  const firstLevel = Math.ceil(zMin / minorM) * minorM;
  for (const triangle of worldTriangles) {
    const zs = triangle.map((p) => p[2]);
    const lo = Math.min(...zs);
    const hi = Math.max(...zs);
    // Skip near-flat triangles: a contour there is sensor jitter, not relief.
    if (hi - lo < 0.3) continue;
    for (let level = Math.max(firstLevel, Math.ceil(lo / minorM) * minorM);
         level <= hi; level += minorM) {
      const iso = level + 1e-4;  // nudge off exact vertex heights
      const crossings = [];
      for (let e = 0; e < 3; e++) {
        const a = triangle[e], b = triangle[(e + 1) % 3];
        if ((a[2] - iso) * (b[2] - iso) < 0) {
          const t = (iso - a[2]) / (b[2] - a[2]);
          crossings.push(toScene(a[0] + t * (b[0] - a[0]),
                                 a[1] + t * (b[1] - a[1]), iso + liftM));
        }
      }
      if (crossings.length === 2) {
        const isMajor = Math.abs(level / majorM - Math.round(level / majorM)) < 1e-6;
        (isMajor ? major : minor).push(
          crossings[0].x, crossings[0].y, crossings[0].z,
          crossings[1].x, crossings[1].y, crossings[1].z);
        if (isMajor) {
          majorMidpoints.push({ level,
            point: crossings[0].clone().add(crossings[1]).multiplyScalar(0.5) });
        }
      }
    }
  }
  return { minor, major, majorMidpoints };
}

// Measured pit depth: region floor vs the median ground of the cells
// bordering the region (the surrounding terrain the wheel would drive on).
function pitDepth(cells, grid) {
  let floor = Infinity;
  const borders = [];
  const members = new Set(cells);
  for (const key of cells) {
    floor = Math.min(floor, grid.get(key).z);
    const [i, j] = key.split(",").map(Number);
    for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const neighborKey = `${i + di},${j + dj}`;
      const neighbor = grid.get(neighborKey);
      if (neighbor && !members.has(neighborKey)) borders.push(neighbor.z);
    }
  }
  if (!borders.length) return null;
  borders.sort((a, b) => a - b);
  return borders[Math.floor(borders.length / 2)] - floor;
}

// Connected hazard regions (WALL 3 / EDGE 4 / OBSTACLE 5 / PIT 6) for
// labeling. Compact hazards (category >= 5) are rare and critical: always
// included; large wall/edge regions respect minCells and the top-N cap.
// Returns [{category, cellCount, centerX, centerY, topZ, depth}] where depth
// is the measured pit depth (category 6 only, else null).
export function hazardRegions(grid, cellSize,
                              { regionMinCells = 8, obstacleMinCells = 1,
                                maxLabels = 10 } = {}) {
  const seen = new Set();
  const regions = [];
  for (const [key, { category }] of grid) {
    if (category < 3 || category > 6 || seen.has(key)) continue;
    const queue = [key];
    seen.add(key);
    const cells = [];
    while (queue.length) {
      const current = queue.pop();
      cells.push(current);
      const [i, j] = current.split(",").map(Number);
      for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const neighborKey = `${i + di},${j + dj}`;
        const neighbor = grid.get(neighborKey);
        if (neighbor && neighbor.category === category && !seen.has(neighborKey)) {
          seen.add(neighborKey);
          queue.push(neighborKey);
        }
      }
    }
    const minCells = category >= 5 ? obstacleMinCells : regionMinCells;
    if (cells.length >= minCells) regions.push({ category, cells });
  }
  regions.sort((a, b) => b.cells.length - a.cells.length);
  const hazards = regions.filter((region) => region.category >= 5);
  const capped = regions.filter((region) => region.category < 5).slice(0, maxLabels);
  return hazards.concat(capped).map((region) => {
    let sumX = 0, sumY = 0, topZ = -Infinity;
    for (const key of region.cells) {
      const [i, j] = key.split(",").map(Number);
      sumX += (i + 0.5) * cellSize;
      sumY += (j + 0.5) * cellSize;
      topZ = Math.max(topZ, grid.get(key).z);
    }
    return { category: region.category, cellCount: region.cells.length,
             centerX: sumX / region.cells.length,
             centerY: sumY / region.cells.length, topZ,
             depth: region.category === 6 ? pitDepth(region.cells, grid) : null };
  });
}
