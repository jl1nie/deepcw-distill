// 256-entry RGB lookup table (dark blue -> teal -> yellow -> white), for the waterfall and
// the decoder-input spectrograms.
const STOPS: [number, number, number, number][] = [
  [0.0, 8, 10, 24],
  [0.25, 20, 50, 110],
  [0.5, 20, 140, 140],
  [0.75, 230, 200, 60],
  [1.0, 255, 255, 240],
];

export const LUT: Uint8ClampedArray = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    let k = 0;
    while (k < STOPS.length - 2 && x > STOPS[k + 1][0]) k++;
    const [x0, r0, g0, b0] = STOPS[k];
    const [x1, r1, g1, b1] = STOPS[k + 1];
    const f = (x - x0) / (x1 - x0);
    lut[i * 3] = r0 + (r1 - r0) * f;
    lut[i * 3 + 1] = g0 + (g1 - g0) * f;
    lut[i * 3 + 2] = b0 + (b1 - b0) * f;
  }
  return lut;
})();
