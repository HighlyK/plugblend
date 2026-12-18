/**
 * @module utils/color
 * Linear/sRGB conversion and physical blackbody color temperature helpers.
 */

export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function linearToSrgb(c: number): number {
  const clamped = Math.max(0, c);
  return clamped <= 0.0031308 ? clamped * 12.92 : 1.055 * Math.pow(clamped, 1 / 2.4) - 0.055;
}

/**
 * Converts a blackbody color temperature in Kelvin (1000K–40000K) to linear RGB `[r, g, b]`
 * using Tanner Helland's approximation followed by sRGB -> Linear conversion.
 */
export function kelvinToLinearRgb(kelvin: number): [number, number, number] {
  const temp = Math.max(1000, Math.min(40000, kelvin)) / 100;
  let r: number;
  let g: number;
  let b: number;

  if (temp <= 66) {
    r = 255;
    g = 99.4708025861 * Math.log(temp) - 161.1195681661;
    b = temp <= 19 ? 0 : 138.5177312231 * Math.log(temp - 10) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(temp - 60, -0.1332047592);
    g = 288.1221695283 * Math.pow(temp - 60, -0.0755148492);
    b = 255;
  }

  return [
    srgbToLinear(clamp01(r / 255)),
    srgbToLinear(clamp01(g / 255)),
    srgbToLinear(clamp01(b / 255)),
  ];
}
