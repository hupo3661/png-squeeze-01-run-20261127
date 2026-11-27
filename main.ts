// png-squeeze-01-run-20261127: squeeze 1280x720 RGBA screenshots into the smallest
// lossless PNG. One file, Node 22 built-ins only, no dependencies, no network, no
// clock reads: every choice is driven by the image bytes alone, so two runs write
// the same bytes.
//
// Pipeline per instance:
//   1. decode the input PNG to RGBA (bit depth 8, any colour type the checker reads)
//   2. pick a lossless form: palette (<=256 colours), grey / grey+alpha, RGB, RGBA,
//      with a tRNS key when one transparent value covers every non-opaque pixel
//   3. filter each row (per-row minimum-sum choice over the five PNG filters)
//   4. deflate with an optimal-parsing LZ77 (hash chains, shortest-path DP) and
//      dynamic Huffman blocks, fixed-block fallback where that wins
//   5. write IHDR [PLTE] [tRNS] IDAT IEND, bit depth 8, non-interlaced
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { inflateSync, deflateSync } from 'node:zlib';

// ---------------------------------------------------------------------------
// CRC-32 (PNG) and Adler-32 (zlib)
// ---------------------------------------------------------------------------

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------------------------------------------------------------------------
// Bit writer: DEFLATE packs bits LSB-first.
// ---------------------------------------------------------------------------

class BitWriter {
  bytes: number[] = [];
  acc = 0;
  nbits = 0;
  bitCount = 0;
  write(code: number, len: number): void {
    this.acc |= (code & ((1 << len) - 1)) << this.nbits;
    this.nbits += len;
    this.bitCount += len;
    while (this.nbits >= 8) {
      this.bytes.push(this.acc & 0xff);
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  // Write a Huffman code whose bits are already in LSB-first emission order.
  writeCode(code: number, len: number): void {
    this.write(code, len);
  }
  finish(): Uint8Array {
    if (this.nbits > 0) {
      this.bytes.push(this.acc & 0xff);
      this.acc = 0;
      this.nbits = 0;
    }
    return Uint8Array.from(this.bytes);
  }
}

// ---------------------------------------------------------------------------
// DEFLATE length / distance tables (RFC 1951 section 3.2.5)
// ---------------------------------------------------------------------------

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

function lenSym(len: number): number {
  // Largest symbol whose base <= len (len 258 maps to symbol 28).
  let lo = 0;
  let hi = 28;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (LEN_BASE[mid] <= len) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function distSym(dist: number): number {
  let lo = 0;
  let hi = 29;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (DIST_BASE[mid] <= dist) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// Fixed Huffman code lengths (RFC 1951 section 3.2.6).
function fixedLitLen(): Uint8Array {
  const l = new Uint8Array(288);
  for (let i = 0; i < 144; i++) l[i] = 8;
  for (let i = 144; i < 256; i++) l[i] = 9;
  for (let i = 256; i < 280; i++) l[i] = 7;
  for (let i = 280; i < 288; i++) l[i] = 8;
  return l;
}
function fixedDistLen(): Uint8Array {
  return new Uint8Array(30).fill(5);
}

// ---------------------------------------------------------------------------
// Huffman codes: build length-limited code lengths from frequencies, then
// canonical codes in LSB-first emission order.
// ---------------------------------------------------------------------------

function reverseBits(code: number, len: number): number {
  let r = 0;
  for (let i = 0; i < len; i++) {
    r = (r << 1) | ((code >> i) & 1);
  }
  return r;
}

// Length-limited Huffman lengths (max 15) from symbol frequencies.
// Uses the classic overflow redistribution (zlib's gen_bitlen approach):
// build an unlimited tree, then move codes down from the longest length.
function buildLengths(freq: Uint32Array, maxLen: number): Uint8Array {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  // Heap of [freq, symbol] nodes; tree built by merging smallest pairs.
  type Node = { f: number; sym: number; left: Node | null; right: Node | null; depth: number };
  const heap: Node[] = [];
  const push = (nd: Node) => {
    heap.push(nd);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p].f <= heap[i].f) break;
      const t = heap[p]; heap[p] = heap[i]; heap[i] = t;
      i = p;
    }
  };
  const pop = (): Node => {
    const top = heap[0];
    const last = heap.pop()!;
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1;
        const r = l + 1;
        let m = i;
        if (l < heap.length && heap[l].f < heap[m].f) m = l;
        if (r < heap.length && heap[r].f < heap[m].f) m = r;
        if (m === i) break;
        const t = heap[m]; heap[m] = heap[i]; heap[i] = t;
        i = m;
      }
    }
    return top;
  };
  let active = 0;
  for (let s = 0; s < n; s++) {
    if (freq[s] > 0) {
      push({ f: freq[s], sym: s, left: null, right: null, depth: 0 });
      active++;
    }
  }
  if (active === 0) return lengths;
  if (active === 1) {
    // One symbol: give it length 1; caller guarantees a second symbol exists.
    for (let s = 0; s < n; s++) if (freq[s] > 0) lengths[s] = 1;
    return lengths;
  }
  while (heap.length > 1) {
    const a = pop();
    const b = pop();
    push({ f: a.f + b.f, sym: -1, left: a, right: b, depth: 0 });
  }
  const walk = (nd: Node, d: number) => {
    if (nd.sym >= 0) {
      lengths[nd.sym] = d;
      return;
    }
    walk(nd.left!, d + 1);
    walk(nd.right!, d + 1);
  };
  walk(heap[0], 0);
  // Limit lengths to maxLen by redistribution.
  let overflow = 0;
  for (let s = 0; s < n; s++) if (lengths[s] > maxLen) overflow++;
  if (overflow > 0) {
    const blCount = new Int32Array(maxLen + 1);
    for (let s = 0; s < n; s++) {
      if (lengths[s] > 0) blCount[Math.min(lengths[s], maxLen)]++;
    }
    // Move overflow codes down: take from the longest length, two at a time.
    let ov = overflow;
    while (ov > 0) {
      let m = maxLen - 1;
      while (m > 0 && blCount[m] === 0) m--;
      blCount[m]--;
      blCount[m + 1] += 2;
      blCount[maxLen]--;
      ov -= 2;
    }
    // Reassign lengths by frequency order (most frequent gets shortest).
    const order: number[] = [];
    for (let s = 0; s < n; s++) if (freq[s] > 0) order.push(s);
    order.sort((a, b) => freq[b] - freq[a] || a - b);
    let idx = 0;
    for (let len = 1; len <= maxLen; len++) {
      for (let k = 0; k < blCount[len]; k++) {
        lengths[order[idx++]] = len;
      }
    }
    for (let s = 0; s < n; s++) if (freq[s] === 0) lengths[s] = 0;
  }
  return lengths;
}

// Canonical Huffman codes from lengths, returned in LSB-first emission order.
function buildCodes(lengths: Uint8Array): { code: Uint16Array; len: Uint8Array } {
  const n = lengths.length;
  const code = new Uint16Array(n);
  const blCount = new Int32Array(16);
  for (let s = 0; s < n; s++) if (lengths[s] > 0) blCount[lengths[s]]++;
  const nextCode = new Int32Array(16);
  let c = 0;
  for (let bits = 1; bits <= 15; bits++) {
    c = (c + blCount[bits - 1]) << 1;
    nextCode[bits] = c;
  }
  for (let s = 0; s < n; s++) {
    const l = lengths[s];
    if (l > 0) {
      code[s] = reverseBits(nextCode[l]++, l);
    }
  }
  return { code, len: lengths };
}

// ---------------------------------------------------------------------------
// PNG decode (bit depth 8, non-interlaced, colour types 0/2/3/4/6) and write.
// ---------------------------------------------------------------------------

const PNG_SIG = [137, 80, 78, 71, 13, 10, 26, 10];
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function chunkBytes(type: string, data: Uint8Array, out: number[]): void {
  out.push((data.length >>> 24) & 0xff, (data.length >>> 16) & 0xff, (data.length >>> 8) & 0xff, data.length & 0xff);
  const typeBytes = [type.charCodeAt(0), type.charCodeAt(1), type.charCodeAt(2), type.charCodeAt(3)];
  out.push(...typeBytes);
  const crcStart = out.length - 4;
  for (let i = 0; i < data.length; i++) out.push(data[i]);
  const crc = crc32(Uint8Array.from(out.slice(crcStart)));
  out.push((crc >>> 24) & 0xff, (crc >>> 16) & 0xff, (crc >>> 8) & 0xff, crc & 0xff);
}

function pngOf(chunks: [string, Uint8Array][]): Uint8Array {
  const out: number[] = [...PNG_SIG];
  for (const [type, data] of chunks) chunkBytes(type, data, out);
  return Uint8Array.from(out);
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

interface Decoded {
  width: number;
  height: number;
  rgba: Uint8Array;
}

function decodePng(bytes: Uint8Array): Decoded {
  for (let i = 0; i < 8; i++) if (bytes[i] !== PNG_SIG[i]) throw new Error('bad PNG signature');
  let at = 8;
  let width = 0;
  let height = 0;
  let colourType = 6;
  let bitDepth = 8;
  let plte: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: number[] = [];
  while (at < bytes.length) {
    const len = (bytes[at] << 24) | (bytes[at + 1] << 16) | (bytes[at + 2] << 8) | bytes[at + 3];
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    if (type === 'IHDR') {
      const v = new DataView(data.buffer, data.byteOffset, data.byteLength);
      width = v.getUint32(0);
      height = v.getUint32(4);
      bitDepth = data[8];
      colourType = data[9];
      if (bitDepth !== 8 || data[12] !== 0) throw new Error('unsupported IHDR');
    } else if (type === 'PLTE') {
      plte = data.slice();
    } else if (type === 'tRNS') {
      trns = data.slice();
    } else if (type === 'IDAT') {
      for (let i = 0; i < data.length; i++) idat.push(data[i]);
    } else if (type === 'IEND') {
      break;
    }
    at += 12 + len;
  }
  const ch = CHANNELS[colourType];
  if (ch === undefined) throw new Error('unsupported colour type ' + colourType);
  const raw = inflateSync(Uint8Array.from(idat));
  const stride = width * ch;
  const rgba = new Uint8Array(width * height * 4);
  const prev = new Uint8Array(stride);
  let rp = 0;
  for (let y = 0; y < height; y++) {
    const f = raw[rp++];
    const row = raw.subarray(rp, rp + stride);
    rp += stride;
    const cur = new Uint8Array(stride);
    const bpp = ch;
    for (let x = 0; x < stride; x++) {
      const left = x >= bpp ? cur[x - bpp] : 0;
      const up = prev[x];
      const upLeft = x >= bpp ? prev[x - bpp] : 0;
      let v: number;
      if (f === 0) v = row[x];
      else if (f === 1) v = row[x] + left;
      else if (f === 2) v = row[x] + up;
      else if (f === 3) v = row[x] + ((left + up) >> 1);
      else if (f === 4) v = row[x] + paeth(left, up, upLeft);
      else throw new Error('bad filter ' + f);
      cur[x] = v & 0xff;
    }
    // Expand to RGBA.
    const base = y * width * 4;
    if (colourType === 6) {
      rgba.set(cur, base);
    } else if (colourType === 2) {
      for (let x = 0; x < width; x++) {
        rgba[base + x * 4] = cur[x * 3];
        rgba[base + x * 4 + 1] = cur[x * 3 + 1];
        rgba[base + x * 4 + 2] = cur[x * 3 + 2];
        rgba[base + x * 4 + 3] = 255;
      }
    } else if (colourType === 0) {
      for (let x = 0; x < width; x++) {
        const g = cur[x];
        rgba[base + x * 4] = g;
        rgba[base + x * 4 + 1] = g;
        rgba[base + x * 4 + 2] = g;
        rgba[base + x * 4 + 3] = 255;
      }
    } else if (colourType === 4) {
      for (let x = 0; x < width; x++) {
        const g = cur[x * 2];
        rgba[base + x * 4] = g;
        rgba[base + x * 4 + 1] = g;
        rgba[base + x * 4 + 2] = g;
        rgba[base + x * 4 + 3] = cur[x * 2 + 1];
      }
    } else if (colourType === 3) {
      for (let x = 0; x < width; x++) {
        const idx = cur[x];
        rgba[base + x * 4] = plte![idx * 3];
        rgba[base + x * 4 + 1] = plte![idx * 3 + 1];
        rgba[base + x * 4 + 2] = plte![idx * 3 + 2];
        rgba[base + x * 4 + 3] = trns && idx < trns.length ? trns[idx] : 255;
      }
    }
    prev.set(cur);
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------------------
// Image analysis: opaque / grey / colours (at most 256).
// ---------------------------------------------------------------------------

interface Colour {
  rgba: [number, number, number, number];
  word: number;
  count: number;
}

function analyse(rgba: Uint8Array): { opaque: boolean; grey: boolean; colours: Colour[] | null } {
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  if (many) return { opaque, grey, colours: null };
  const colours: Colour[] = [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]] as [number, number, number, number], word: c, count: counts.get(c)! };
  });
  return { opaque, grey, colours };
}

// One fully transparent value (grey or RGB) the image may key by tRNS instead
// of an alpha channel: every pixel opaque or that exact value at alpha 0, and
// no opaque pixel of the same value. Null when there is none.
function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

interface PaletteForm {
  plte: Uint8Array;
  trns: Uint8Array | null;
  indices: Uint8Array;
}

function paletteForm(rgba: Uint8Array, colours: Colour[], order: 'count' | 'luminance'): PaletteForm {
  const lum = (c: Colour) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const entries = [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const indexOf = new Map<number, number>();
  entries.forEach((c, i) => indexOf.set(c.word, i));
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = indexOf.get(u32[i])!;
  const plte = new Uint8Array(entries.length * 3);
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
  });
  let trnsCount = 0;
  for (const c of entries) if (c.rgba[3] !== 255) trnsCount++;
  let trns: Uint8Array | null = null;
  if (trnsCount > 0) {
    trns = new Uint8Array(trnsCount);
    for (let i = 0; i < trnsCount; i++) trns[i] = entries[i].rgba[3];
  }
  return { plte, trns, indices };
}

// ---------------------------------------------------------------------------
// PNG row filters.
// ---------------------------------------------------------------------------

function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? cur[i - bpp] : 0;
      const up = prev === null ? 0 : prev[i];
      out[i] = cur[i] - ((left + up) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? cur[i - bpp] : 0;
      const up = prev === null ? 0 : prev[i];
      const upLeft = i >= bpp && prev !== null ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(left, up, upLeft);
    }
  }
}

function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

// Filter every row by `choice`: a fixed filter type (0-4), 'minsum' (per-row
// minimum-sum heuristic, lowest type on a tie), 'pairs' (per-row, the filter
// with the fewest distinct byte pairs), or 'brute' (per-row, the filter whose
// zlib level-4 stream over the row, with the previous 32 KiB of filtered data
// as dictionary, is smallest; lowest type on a tie).
const BRUTE_CONTEXT = 32768;
function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}
function filtered(samples: Uint8Array, width: number, height: number, bpp: number, choice: number | 'minsum' | 'pairs' | 'brute'): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = new Uint8Array(stride);
  const trialRow = new Uint8Array(stride + 1);
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial);
      let cost: number;
      if (choice === 'minsum') {
        cost = signedSum(trial);
      } else if (choice === 'pairs') {
        cost = pairsOf(trial, seen, ++stamp);
      } else {
        trialRow[0] = t;
        trialRow.set(trial, 1);
        const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
        cost = deflateSync(
          trialRow,
          before.length === 0 ? { level: 4, memLevel: 9 } : { level: 4, memLevel: 9, dictionary: before },
        ).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw[at] = type;
    filterRow(type, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
  }
  return raw;
}

// ---------------------------------------------------------------------------
// Deflate: optimal-parsing LZ77 (hash chains + shortest-path DP) with dynamic
// Huffman blocks, fixed-block fallback, stored fallback.
// ---------------------------------------------------------------------------

const MAX_MATCH = 258;
const MIN_MATCH = 3;
const MAX_CHAIN = 64;
const BLOCK_SIZE = 262144;
const HASH_BITS = 15;
const HASH_MASK = (1 << HASH_BITS) - 1;
const HASH_SHIFT = 32 - HASH_BITS;

// Token path of one block: for each position, len 0 = literal, else a match.
interface BlockPath {
  lens: Uint16Array; // per output position: 0 literal, else match length
  dists: Int32Array; // per output position: match distance (0 for literal)
  count: number; // number of tokens
}

function hash3(d: Uint8Array, i: number): number {
  return (((d[i] << 16) ^ (d[i + 1] << 8) ^ d[i + 2]) * 2654435761) >>> HASH_SHIFT;
}

function matchLen(d: Uint8Array, a: number, b: number, maxLen: number, minLen: number): number {
  let len = 0;
  const limit = Math.min(maxLen, d.length - b);
  // Four bytes per branch while they match.
  while (len + 4 <= limit) {
    if (d[a + len] !== d[b + len] || d[a + len + 1] !== d[b + len + 1] || d[a + len + 2] !== d[b + len + 2] || d[a + len + 3] !== d[b + len + 3]) break;
    len += 4;
  }
  while (len < limit && d[a + len] === d[b + len]) len++;
  return len < minLen ? 0 : len;
}

// Lengths that end a DEFLATE length-symbol group: within a group the code
// length is fixed and only extra bits grow, so the longest length of a group
// dominates the shorter ones for the DP relaxation.
const LEN_RANGE_END = (() => {
  const end = new Uint8Array(259);
  for (let l = 3; l <= 258; l++) {
    if (l === 258 || lenSym(l + 1) !== lenSym(l)) end[l] = 1;
  }
  return end;
})();

// One optimal-parsing pass over data[start, end) with the given code lengths.
// Returns the token path and its bit cost (excluding the block header).
function optimalParse(
  data: Uint8Array,
  start: number,
  end: number,
  litLen: Uint8Array,
  lenLen: Uint8Array,
  distLen: Uint8Array,
  maxChain: number = MAX_CHAIN,
): { path: BlockPath; bits: number } {
  const n = end - start;
  const cost = new Float64Array(n + 1);
  cost.fill(Infinity);
  cost[0] = 0;
  const prevLen = new Uint16Array(n + 1);
  const prevDist = new Int32Array(n + 1);
  const head = new Int32Array(1 << HASH_BITS).fill(-1);
  const prevPos = new Int32Array(n);
  // Precomputed token costs: literal cost by byte, match cost by (length,
  // distance) via flat tables, so the inner loop does no calls or searches.
  const litCostArr = litLen;
  const lenCostArr = new Float64Array(259);
  for (let l = 3; l <= 258; l++) {
    const ls = lenSym(l);
    lenCostArr[l] = lenLen[ls] + LEN_EXTRA[ls];
  }
  const distCostArr = new Float64Array(32769);
  for (let dist = 1; dist <= 32768; dist++) {
    const ds = distSym(dist);
    distCostArr[dist] = distLen[ds] + DIST_EXTRA[ds];
  }
  for (let i = 0; i < n; i++) {
    if (cost[i] === Infinity) continue;
    const pos = start + i;
    // Literal.
    const lc = cost[i] + litCostArr[data[pos]];
    if (lc < cost[i + 1]) {
      cost[i + 1] = lc;
      prevLen[i + 1] = 0;
      prevDist[i + 1] = 0;
    }
    // Matches from the hash chain.
    if (i + MIN_MATCH <= n) {
      const h = hash3(data, pos);
      let cur = head[h];
      let chain = 0;
      let best = MIN_MATCH - 1;
      const maxLen = Math.min(MAX_MATCH, n - i);
      while (cur >= 0 && chain < maxChain) {
        chain++;
        const dist = i - cur;
        if (dist > 32768) break;
        // Quick reject: a candidate can only beat `best` if the byte at index
        // `best` matches (bytes 0..2 match by the 3-byte hash). This prunes
        // nearly every candidate to a single comparison.
        if (best < maxLen && data[start + cur + best] !== data[pos + best]) {
          cur = prevPos[cur];
          continue;
        }
        const len = matchLen(data, start + cur, pos, maxLen, best + 1);
        if (len > best) {
          // Relax only the longest length of each length-symbol group this
          // candidate newly offers (plus its longest length): within a group
          // a shorter length is dominated by the group's longest.
          const dc = distCostArr[dist];
          for (let l = best + 1; l <= len; l++) {
            if (l !== len && !LEN_RANGE_END[l]) continue;
            const c = cost[i] + lenCostArr[l] + dc;
            if (c < cost[i + l]) {
              cost[i + l] = c;
              prevLen[i + l] = l;
              prevDist[i + l] = dist;
            }
          }
          best = len;
          if (best >= 128 || best >= maxLen) break;
        }
        cur = prevPos[cur];
      }
      // Insert this position into its chain for later positions.
      prevPos[i] = head[h];
      head[h] = i;
    }
  }
  // Reconstruct the path backwards.
  const lens = new Uint16Array(n + 1);
  const dists = new Int32Array(n + 1);
  let count = 0;
  let i = n;
  while (i > 0) {
    const l = prevLen[i];
    if (l === 0) {
      lens[count] = 0;
      dists[count] = 0;
      count++;
      i -= 1;
    } else {
      lens[count] = l;
      dists[count] = prevDist[i];
      count++;
      i -= l;
    }
  }
  // Reverse into forward order.
  const flens = new Uint16Array(count);
  const fdists = new Int32Array(count);
  for (let k = 0; k < count; k++) {
    flens[k] = lens[count - 1 - k];
    fdists[k] = dists[count - 1 - k];
  }
  return { path: { lens: flens, dists: fdists, count }, bits: cost[n] };
}

// Count literal/length and distance symbol frequencies of a path.
function countFreq(data: Uint8Array, start: number, path: BlockPath): { litFreq: Uint32Array; distFreq: Uint32Array } {
  const litFreq = new Uint32Array(288);
  const distFreq = new Uint32Array(30);
  let pos = start;
  for (let k = 0; k < path.count; k++) {
    const l = path.lens[k];
    if (l === 0) {
      litFreq[data[pos]]++;
      pos++;
    } else {
      const ls = lenSym(l);
      litFreq[257 + ls]++;
      distFreq[distSym(path.dists[k])]++;
      pos += l;
    }
  }
  litFreq[256]++; // end of block
  return { litFreq, distFreq };
}

// Bit length of a dynamic Huffman block header for the given code lengths.
function dynamicHeaderBits(litLen: Uint8Array, distLen: Uint8Array): number {
  // Trim trailing zero lengths: HLIT >= 257, HDIST >= 1.
  let hlit = 288;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  // Run-length encode the combined code lengths (cl symbols 0..18).
  const lens: number[] = [];
  for (let i = 0; i < hlit; i++) lens.push(litLen[i]);
  for (let i = 0; i < hdist; i++) lens.push(distLen[i]);
  const clFreq = new Uint32Array(19);
  const runs: [number, number][] = []; // [symbol, extraCount]
  let i = 0;
  while (i < lens.length) {
    const v = lens[i];
    let run = 1;
    while (i + run < lens.length && lens[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) {
        const take = Math.min(left, 138);
        clFreq[18]++;
        runs.push([18, take]);
        left -= take;
      }
      if (left >= 3) {
        clFreq[17]++;
        runs.push([17, left]);
      } else {
        for (let k = 0; k < left; k++) {
          clFreq[0]++;
          runs.push([0, 1]);
        }
      }
    } else {
      clFreq[v]++;
      runs.push([v, 1]);
      let left = run - 1;
      while (left >= 3) {
        const take = Math.min(left, 6);
        clFreq[16]++;
        runs.push([16, take]);
        left -= take;
      }
      for (let k = 0; k < left; k++) {
        clFreq[v]++;
        runs.push([v, 1]);
      }
    }
    i += run;
  }
  const clLen = buildLengths(clFreq, 7);
  // Header: 5 (HLIT) + 5 (HDIST) + 4 (HCLEN) + 3*19 (cl lengths) + RLE body.
  let bits = 5 + 5 + 4 + 3 * 19;
  for (const [sym, extra] of runs) {
    bits += clLen[sym];
    if (sym === 16) bits += 2;
    else if (sym === 17) bits += 3;
    else if (sym === 18) bits += 7;
  }
  return bits;
}

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// Emit one block (dynamic or fixed Huffman) into the bit writer.
function emitBlock(
  w: BitWriter,
  data: Uint8Array,
  start: number,
  path: BlockPath,
  litLen: Uint8Array,
  distLen: Uint8Array,
  dynamic: boolean,
  isFinal: boolean,
): void {
  const litCodes = buildCodes(litLen);
  const distCodes = buildCodes(distLen);
  if (dynamic) {
    w.write(isFinal ? 1 : 0, 1);
    w.write(2, 2); // BTYPE dynamic
    let hlit = 288;
    while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
    let hdist = 30;
    while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
    const lens: number[] = [];
    for (let i = 0; i < hlit; i++) lens.push(litLen[i]);
    for (let i = 0; i < hdist; i++) lens.push(distLen[i]);
    // RLE of the code lengths, as counted in dynamicHeaderBits.
    const clFreq = new Uint32Array(19);
    const runs: [number, number][] = [];
    let i = 0;
    while (i < lens.length) {
      const v = lens[i];
      let run = 1;
      while (i + run < lens.length && lens[i + run] === v) run++;
      if (v === 0) {
        let left = run;
        while (left >= 11) {
          const take = Math.min(left, 138);
          clFreq[18]++;
          runs.push([18, take]);
          left -= take;
        }
        if (left >= 3) {
          clFreq[17]++;
          runs.push([17, left]);
        } else {
          for (let k = 0; k < left; k++) {
            clFreq[0]++;
            runs.push([0, 1]);
          }
        }
      } else {
        clFreq[v]++;
        runs.push([v, 1]);
        let left = run - 1;
        while (left >= 3) {
          const take = Math.min(left, 6);
          clFreq[16]++;
          runs.push([16, take]);
          left -= take;
        }
        for (let k = 0; k < left; k++) {
          clFreq[v]++;
          runs.push([v, 1]);
        }
      }
      i += run;
    }
    const clLen = buildLengths(clFreq, 7);
    let hclen = 19;
    while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
    w.write(hlit - 257, 5);
    w.write(hdist - 1, 5);
    w.write(hclen - 4, 4);
    for (let k = 0; k < hclen; k++) w.write(clLen[CL_ORDER[k]], 3);
    const clCodes = buildCodes(clLen);
    for (const [sym, extra] of runs) {
      w.writeCode(clCodes.code[sym], clCodes.len[sym]);
      if (sym === 16) w.write(extra - 3, 2);
      else if (sym === 17) w.write(extra - 3, 3);
      else if (sym === 18) w.write(extra - 11, 7);
    }
  } else {
    w.write(isFinal ? 1 : 0, 1);
    w.write(1, 2); // BTYPE fixed
  }
  let pos = start;
  for (let k = 0; k < path.count; k++) {
    const l = path.lens[k];
    if (l === 0) {
      const sym = data[pos++];
      w.writeCode(litCodes.code[sym], litCodes.len[sym]);
    } else {
      const ls = lenSym(l);
      w.writeCode(litCodes.code[257 + ls], litCodes.len[257 + ls]);
      if (LEN_EXTRA[ls] > 0) w.write(l - LEN_BASE[ls], LEN_EXTRA[ls]);
      const d = path.dists[k];
      const ds = distSym(d);
      w.writeCode(distCodes.code[ds], distCodes.len[ds]);
      if (DIST_EXTRA[ds] > 0) w.write(d - DIST_BASE[ds], DIST_EXTRA[ds]);
      pos += l;
    }
  }
  w.writeCode(litCodes.code[256], litCodes.len[256]); // end of block
}

// Bit cost of a token path under the given code lengths (excluding the
// block header and the end-of-block symbol).
function pathBits(
  data: Uint8Array,
  start: number,
  path: BlockPath,
  litLen: Uint8Array,
  lenLen: Uint8Array,
  distLen: Uint8Array,
): number {
  let bits = 0;
  let pos = start;
  for (let k = 0; k < path.count; k++) {
    const l = path.lens[k];
    if (l === 0) {
      bits += litLen[data[pos++]];
    } else {
      const ls = lenSym(l);
      bits += lenLen[ls] + LEN_EXTRA[ls];
      const ds = distSym(path.dists[k]);
      bits += distLen[ds] + DIST_EXTRA[ds];
      pos += l;
    }
  }
  return bits;
}

// Deflate `data` into a zlib stream. Returns the compressed bytes.
function deflate(data: Uint8Array): Uint8Array {
  if (data.length === 0) {
    const w = new BitWriter();
    w.write(1, 1);
    w.write(1, 2);
    w.writeCode(buildCodes(fixedLitLen()).code[256], 7);
    const body = w.finish();
    const out = new Uint8Array(2 + body.length + 4);
    out[0] = 0x78;
    out[1] = 0xda;
    out.set(body, 2);
    new DataView(out.buffer).setUint32(2 + body.length, adler32(data));
    return out;
  }
  const fixedLit = fixedLitLen();
  const fixedDist = fixedDistLen();
  const w = new BitWriter();
  const nBlocks = Math.max(1, Math.ceil(data.length / BLOCK_SIZE));
  for (let b = 0; b < nBlocks; b++) {
    const start = b * BLOCK_SIZE;
    const end = Math.min(data.length, start + BLOCK_SIZE);
    const isFinal = b === nBlocks - 1;
    // Pass 1: optimal parse under fixed Huffman costs. The dynamic Huffman
    // codes are built from a path's own frequencies, so every symbol the
    // path uses has a non-zero code length.
    const p1 = optimalParse(data, start, end, fixedLit, fixedLit.slice(257, 286), fixedDist);
    const f1 = countFreq(data, start, p1.path);
    if (f1.distFreq.every((f) => f === 0)) f1.distFreq[0] = 1; // at least one dist code
    const dyn1Lit = buildLengths(f1.litFreq, 15);
    const dyn1Dist = buildLengths(f1.distFreq, 15);
    const fixedBits = p1.bits + 3 + fixedLit[256];
    const dyn1Bits =
      pathBits(data, start, p1.path, dyn1Lit, dyn1Lit.slice(257, 286), dyn1Dist) + 3 + dyn1Lit[256] + dynamicHeaderBits(dyn1Lit, dyn1Dist);
    // Pass 2: re-parse under the pass-1 dynamic costs, so the path adapts to
    // the code lengths it will actually be written with; rebuild the codes
    // from the new path's own frequencies before emitting it. The second
    // pass costs as much as the first, so it runs only on the smaller
    // streams, where its gain per second is highest; the large streams keep
    // the pass-1 path, which the comparisons below still weigh fairly.
    if (data.length <= 3000000) {
      const p2 = optimalParse(data, start, end, dyn1Lit, dyn1Lit.slice(257, 286), dyn1Dist);
      const f2 = countFreq(data, start, p2.path);
      if (f2.distFreq.every((f) => f === 0)) f2.distFreq[0] = 1;
      const dyn2Lit = buildLengths(f2.litFreq, 15);
      const dyn2Dist = buildLengths(f2.distFreq, 15);
      const dyn2Bits =
        pathBits(data, start, p2.path, dyn2Lit, dyn2Lit.slice(257, 286), dyn2Dist) + 3 + dyn2Lit[256] + dynamicHeaderBits(dyn2Lit, dyn2Dist);
      if (fixedBits <= dyn1Bits && fixedBits <= dyn2Bits) {
        emitBlock(w, data, start, p1.path, fixedLit, fixedDist, false, isFinal);
      } else if (dyn1Bits <= dyn2Bits) {
        emitBlock(w, data, start, p1.path, dyn1Lit, dyn1Dist, true, isFinal);
      } else {
        emitBlock(w, data, start, p2.path, dyn2Lit, dyn2Dist, true, isFinal);
      }
    } else if (fixedBits <= dyn1Bits) {
      emitBlock(w, data, start, p1.path, fixedLit, fixedDist, false, isFinal);
    } else {
      emitBlock(w, data, start, p1.path, dyn1Lit, dyn1Dist, true, isFinal);
    }
  }
  const body = w.finish();
  // Stored fallback: a stored stream is 5 bytes per 64 KiB block + 6 overhead.
  const storedLen = 2 + 5 * Math.max(1, Math.ceil(data.length / 65535)) + data.length + 4;
  if (body.length + 6 >= storedLen) {
    const out = new Uint8Array(storedLen);
    out[0] = 0x78;
    out[1] = 0x01;
    let at = 2;
    const blocks = Math.max(1, Math.ceil(data.length / 65535));
    for (let k = 0; k < blocks; k++) {
      const from = k * 65535;
      const len = Math.min(65535, data.length - from);
      out[at] = k === blocks - 1 ? 1 : 0;
      out[at + 1] = len & 0xff;
      out[at + 2] = len >>> 8;
      out[at + 3] = ~len & 0xff;
      out[at + 4] = (~len >>> 8) & 0xff;
      out.set(data.subarray(from, from + len), at + 5);
      at += 5 + len;
    }
    new DataView(out.buffer).setUint32(at, adler32(data));
    return out;
  }
  const out = new Uint8Array(2 + body.length + 4);
  out[0] = 0x78;
  out[1] = 0xda;
  out.set(body, 2);
  new DataView(out.buffer).setUint32(2 + body.length, adler32(data));
  return out;
}

// ---------------------------------------------------------------------------
// Entry: pick the smallest lossless form per instance and write it.
// ---------------------------------------------------------------------------

interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  filters: (number | 'minsum' | 'pairs' | 'brute')[];
}

function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance'] as const) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters: [0, 'minsum', 'brute'] });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct]!;
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: [0, 1, 2, 4, 'minsum', 'pairs', 'brute'] });
  return forms;
}

function pngOfForm(width: number, height: number, form: Form, idat: Uint8Array): Uint8Array {
  const chunks: [string, Uint8Array][] = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

function encodeImage(rgba: Uint8Array, width: number, height: number): Uint8Array {
  // Screen every (form, filter) candidate with zlib level 1 (fast C code),
  // then run the optimal-parsing deflate on the winner only. The level-1
  // ranking tracks the final ranking: gaps that matter (like an unfiltered
  // transparent capture beating every filter) show at any level.
  let bestForm: Form | null = null;
  let bestData: Uint8Array | null = null;
  let bestScore = Infinity;
  for (const form of formsOf(rgba)) {
    const overhead = 57 + (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
    for (const choice of form.filters) {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const score = deflateSync(data, { level: 1 }).length + overhead;
      if (score < bestScore) {
        bestScore = score;
        bestForm = form;
        bestData = data;
      }
    }
  }
  return pngOfForm(width, height, bestForm!, deflate(bestData!));
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), encodeImage(image.rgba, image.width, image.height));
}
