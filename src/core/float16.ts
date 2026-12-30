/**
 * Exact IEEE 754 binary16 (float16) <-> binary32 (float32) conversion utilities.
 * Used to decode demo_features.bin and compactly persist local 1536-d vision features.
 */

const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);

/** Convert a single IEEE 754 float16 bit pattern (uint16) to JS number (float32). */
export function float16ToFloat32(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h >> 10) & 0x1f;
  const mant = h & 0x03ff;

  let bits: number;
  if (exp === 0) {
    if (mant === 0) {
      bits = sign;
    } else {
      // Subnormal float16 -> normalized float32
      let m = mant;
      let e = -14;
      while ((m & 0x0400) === 0) {
        m <<= 1;
        e -= 1;
      }
      m &= 0x03ff;
      bits = sign | ((e + 127) << 23) | (m << 13);
    }
  } else if (exp === 0x1f) {
    // Inf or NaN
    bits = sign | 0x7f800000 | (mant << 13);
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }

  u32View[0] = bits;
  return f32View[0];
}

/** Convert a single float32 number to IEEE 754 float16 bit pattern (round-to-nearest-even). */
export function float32ToFloat16(val: number): number {
  f32View[0] = val;
  const bits = u32View[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = ((bits >>> 23) & 0xff) - 127;
  const mant = bits & 0x007fffff;

  if (exp === 128) {
    // Inf or NaN
    return sign | 0x7c00 | (mant ? 0x0200 | (mant >>> 13) : 0);
  }
  if (exp > 15) {
    // Overflow to Inf
    return sign | 0x7c00;
  }
  if (exp >= -14) {
    // Normal float16
    const hExp = exp + 15;
    const roundBit = 0x00001000;
    const rounded = mant + roundBit;
    // Tie-to-even check
    const tie = (mant & 0x00001fff) === roundBit && (mant & 0x00002000) === 0;
    const hMant = tie ? mant >>> 13 : rounded >>> 13;
    if (hMant >= 0x0400) {
      const nextExp = hExp + 1;
      return nextExp >= 31 ? sign | 0x7c00 : sign | (nextExp << 10);
    }
    return sign | (hExp << 10) | hMant;
  }
  if (exp >= -24) {
    // Subnormal float16
    const shift = -14 - exp;
    const fullMant = 0x00800000 | mant;
    const half = 1 << (shift + 12);
    const shifted = (fullMant + half) >>> (shift + 13);
    return sign | shifted;
  }
  return sign;
}

/** Decode a little-endian float16 byte buffer into a Float32Array. */
export function decodeFloat16Buffer(buffer: ArrayBuffer): Float32Array {
  const u16 = new Uint16Array(buffer);
  return decodeFloat16Array(u16);
}

/** Decode a little-endian float16 Uint8Array view into a Float32Array. */
export function decodeFloat16Bytes(bytes: Uint8Array): Float32Array {
  if (bytes.byteOffset % 2 === 0) {
    const u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >>> 1);
    return decodeFloat16Array(u16);
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return decodeFloat16Buffer(copy.buffer);
}

/** Decode a Uint16Array of IEEE 754 float16 bit patterns into a Float32Array. */
export function decodeFloat16Array(u16: Uint16Array): Float32Array {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    out[i] = float16ToFloat32(u16[i]);
  }
  return out;
}

/** Encode a Float32Array into a Uint16Array of IEEE 754 float16 bit patterns. */
export function encodeFloat16Array(f32: Float32Array): Uint16Array {
  const out = new Uint16Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    out[i] = float32ToFloat16(f32[i]);
  }
  return out;
}
