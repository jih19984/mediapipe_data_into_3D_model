export const POSE_LANDMARK_COUNT = 33;
export const HAND_LANDMARK_COUNT = 21;
export const TOTAL_LANDMARK_COUNT = POSE_LANDMARK_COUNT + HAND_LANDMARK_COUNT * 2;

export const LEFT_HAND_OFFSET = POSE_LANDMARK_COUNT;
export const RIGHT_HAND_OFFSET = POSE_LANDMARK_COUNT + HAND_LANDMARK_COUNT;

export const POSE_CONNECTIONS = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 7],
  [0, 4],
  [4, 5],
  [5, 6],
  [6, 8],
  [9, 10],
  [11, 12],
  [11, 13],
  [13, 15],
  [15, 17],
  [15, 19],
  [17, 19],
  [12, 14],
  [14, 16],
  [16, 18],
  [14, 20],
  [16, 22],
  [20, 22],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [24, 26],
  [25, 27],
  [27, 29],
  [29, 31],
  [26, 28],
  [28, 30],
  [30, 32],
];

export const HAND_CONNECTIONS = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [13, 17],
  [17, 18],
  [18, 19],
  [19, 20],
];

export const CONNECTIONS = [
  ...POSE_CONNECTIONS,
  ...HAND_CONNECTIONS.map(([s, e]) => [LEFT_HAND_OFFSET + s, LEFT_HAND_OFFSET + e]),
  ...HAND_CONNECTIONS.map(([s, e]) => [RIGHT_HAND_OFFSET + s, RIGHT_HAND_OFFSET + e]),
  [15, LEFT_HAND_OFFSET + 0],
  [16, RIGHT_HAND_OFFSET + 0],
];

export function fillLandmarkPositions(outPositions, frame, opts) {
  const { scaleXY, scaleZ, transform } = opts;

  const t = transform ?? {};
  const mulX = t.mulX ?? 1;
  const addX = t.addX ?? 0;
  const mulY = t.mulY ?? 1;
  const addY = t.addY ?? 0;
  const mulZ = t.mulZ ?? 1;
  const addZ = t.addZ ?? 0;

  for (let i = 0; i < POSE_LANDMARK_COUNT; i += 1) {
    const base = i * 4;
    const x = frame[base + 0];
    const y = frame[base + 1];
    const z = frame[base + 2];

    const o = i * 3;
    outPositions[o + 0] = (mulX * x + addX) * scaleXY;
    outPositions[o + 1] = (mulY * y + addY) * scaleXY;
    outPositions[o + 2] = (mulZ * z + addZ) * scaleXY * scaleZ;
  }

  for (let i = 0; i < HAND_LANDMARK_COUNT; i += 1) {
    const base = 132 + i * 3;
    const x = frame[base + 0];
    const y = frame[base + 1];
    const z = frame[base + 2];

    const idx = LEFT_HAND_OFFSET + i;
    const o = idx * 3;
    outPositions[o + 0] = (mulX * x + addX) * scaleXY;
    outPositions[o + 1] = (mulY * y + addY) * scaleXY;
    outPositions[o + 2] = (mulZ * z + addZ) * scaleXY * scaleZ;
  }

  for (let i = 0; i < HAND_LANDMARK_COUNT; i += 1) {
    const base = 195 + i * 3;
    const x = frame[base + 0];
    const y = frame[base + 1];
    const z = frame[base + 2];

    const idx = RIGHT_HAND_OFFSET + i;
    const o = idx * 3;
    outPositions[o + 0] = (mulX * x + addX) * scaleXY;
    outPositions[o + 1] = (mulY * y + addY) * scaleXY;
    outPositions[o + 2] = (mulZ * z + addZ) * scaleXY * scaleZ;
  }
}

export function fillLineSegmentsPositions(outLinePositions, landmarkPositions, connections) {
  for (let i = 0; i < connections.length; i += 1) {
    const [a, b] = connections[i];

    const a3 = a * 3;
    const b3 = b * 3;

    const o = i * 2 * 3;

    outLinePositions[o + 0] = landmarkPositions[a3 + 0];
    outLinePositions[o + 1] = landmarkPositions[a3 + 1];
    outLinePositions[o + 2] = landmarkPositions[a3 + 2];

    outLinePositions[o + 3] = landmarkPositions[b3 + 0];
    outLinePositions[o + 4] = landmarkPositions[b3 + 1];
    outLinePositions[o + 5] = landmarkPositions[b3 + 2];
  }
}
