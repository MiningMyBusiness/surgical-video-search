/**
 * Dependency-free Hugging Face BertTokenizer (uncased WordPiece) for
 * ncbi/MedCPT-Query-Encoder (PubMedBERT vocabulary: [PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4).
 *
 * Implements exact Hugging Face BasicTokenizer + WordpieceTokenizer rules:
 * 1. Control character cleaning & whitespace normalization
 * 2. CJK ideograph space padding
 * 3. Whitespace splitting, lowercasing, Unicode NFD accent stripping (category Mn)
 * 4. Punctuation splitting (ASCII punctuation ranges + Unicode category P*)
 * 5. Greedy longest-match WordPiece (maxInputCharsPerWord = 100)
 * 6. Sequence framing ([CLS] ... [SEP]), truncation at maxLength = 128, optional batch padding
 */

export interface TokenizedSingle {
  inputIds: number[];
  attentionMask: number[];
}

export interface TokenizedBatch {
  inputIds: BigInt64Array;
  attentionMask: BigInt64Array;
  batchSize: number;
  seqLen: number;
}

const RE_CONTROL = /\p{Cc}|\p{Cf}/u;
const RE_WHITESPACE_ZS = /\p{Zs}/u;
const RE_COMBINING_MN = /\p{Mn}/gu;
const RE_UNICODE_PUNCT = /\p{P}/u;

function isWhitespace(ch: string): boolean {
  if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r") return true;
  return RE_WHITESPACE_ZS.test(ch);
}

function isControl(ch: string): boolean {
  if (ch === "\t" || ch === "\n" || ch === "\r") return false;
  return RE_CONTROL.test(ch);
}

function isChineseChar(cp: number): boolean {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f)
  );
}

function isPunctuation(ch: string): boolean {
  const cp = ch.codePointAt(0)!;
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return RE_UNICODE_PUNCT.test(ch);
}

function cleanText(text: string): string {
  const out: string[] = [];
  for (const ch of text) {
    const cp = ch.codePointAt(0)!;
    if (cp === 0 || cp === 0xfffd || isControl(ch)) continue;
    if (isWhitespace(ch)) {
      out.push(" ");
    } else {
      out.push(ch);
    }
  }
  return out.join("");
}

function tokenizeChineseChars(text: string): string {
  const out: string[] = [];
  for (const ch of text) {
    const cp = ch.codePointAt(0)!;
    if (isChineseChar(cp)) {
      out.push(" ", ch, " ");
    } else {
      out.push(ch);
    }
  }
  return out.join("");
}

function whitespaceTokenize(text: string): string[] {
  const trimmed = text.trim();
  if (!trimmed) return [];
  return trimmed.split(/\s+/);
}

function stripAccents(token: string): string {
  return token.normalize("NFD").replace(RE_COMBINING_MN, "");
}

function splitOnPunctuation(token: string): string[] {
  const output: string[] = [];
  let current: string[] = [];
  for (const ch of token) {
    if (isPunctuation(ch)) {
      if (current.length > 0) {
        output.push(current.join(""));
        current = [];
      }
      output.push(ch);
    } else {
      current.push(ch);
    }
  }
  if (current.length > 0) {
    output.push(current.join(""));
  }
  return output;
}

export class WordPieceTokenizer {
  private readonly vocab: Map<string, number>;
  readonly padId: number;
  readonly unkId: number;
  readonly clsId: number;
  readonly sepId: number;
  readonly maxLength: number;
  readonly maxInputCharsPerWord: number;

  constructor(
    vocabObj: Record<string, number>,
    options: { maxLength?: number; maxInputCharsPerWord?: number } = {},
  ) {
    this.vocab = new Map(Object.entries(vocabObj));
    this.maxLength = options.maxLength ?? 128;
    this.maxInputCharsPerWord = options.maxInputCharsPerWord ?? 100;

    const padId = this.vocab.get("[PAD]");
    const unkId = this.vocab.get("[UNK]");
    const clsId = this.vocab.get("[CLS]");
    const sepId = this.vocab.get("[SEP]");
    if (
      padId === undefined ||
      unkId === undefined ||
      clsId === undefined ||
      sepId === undefined
    ) {
      throw new Error("vocab.json is missing required special tokens ([PAD], [UNK], [CLS], [SEP])");
    }
    this.padId = padId;
    this.unkId = unkId;
    this.clsId = clsId;
    this.sepId = sepId;
  }

  private basicTokenize(text: string): string[] {
    const cleaned = tokenizeChineseChars(cleanText(text));
    const origTokens = whitespaceTokenize(cleaned);
    const splitTokens: string[] = [];
    for (const orig of origTokens) {
      const lowered = stripAccents(orig.toLowerCase());
      for (const piece of splitOnPunctuation(lowered)) {
        if (piece.length > 0) splitTokens.push(piece);
      }
    }
    return whitespaceTokenize(splitTokens.join(" "));
  }

  private wordpieceTokenize(token: string): number[] {
    const chars = Array.from(token);
    if (chars.length > this.maxInputCharsPerWord) {
      return [this.unkId];
    }

    const ids: number[] = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length;
      let matchedId: number | undefined;
      while (start < end) {
        let substr = chars.slice(start, end).join("");
        if (start > 0) substr = "##" + substr;
        const id = this.vocab.get(substr);
        if (id !== undefined) {
          matchedId = id;
          break;
        }
        end -= 1;
      }
      if (matchedId === undefined) {
        return [this.unkId];
      }
      ids.push(matchedId);
      start = end;
    }
    return ids;
  }

  /** Encode a single string to [CLS, ...wordpieceIds, SEP] (truncated to maxLength). */
  encode(text: string): TokenizedSingle {
    const basicTokens = this.basicTokenize(text);
    const maxContent = this.maxLength - 2;
    const wpIds: number[] = [];

    for (const tok of basicTokens) {
      if (wpIds.length >= maxContent) break;
      const ids = this.wordpieceTokenize(tok);
      for (const id of ids) {
        if (wpIds.length >= maxContent) break;
        wpIds.push(id);
      }
    }

    const inputIds = [this.clsId, ...wpIds, this.sepId];
    const attentionMask = new Array<number>(inputIds.length).fill(1);
    return { inputIds, attentionMask };
  }

  /** Encode a batch of strings into right-padded BigInt64Array tensors [B, L] for ONNX Runtime. */
  encodeBatch(texts: string[]): TokenizedBatch {
    const singles = texts.map((t) => this.encode(t));
    const batchSize = singles.length;
    const seqLen = singles.reduce((max, s) => Math.max(max, s.inputIds.length), 0);

    const inputIds = new BigInt64Array(batchSize * seqLen);
    const attentionMask = new BigInt64Array(batchSize * seqLen);
    const padBig = BigInt(this.padId);

    for (let b = 0; b < batchSize; b++) {
      const { inputIds: ids, attentionMask: mask } = singles[b];
      const base = b * seqLen;
      for (let i = 0; i < seqLen; i++) {
        if (i < ids.length) {
          inputIds[base + i] = BigInt(ids[i]);
          attentionMask[base + i] = BigInt(mask[i]);
        } else {
          inputIds[base + i] = padBig;
          attentionMask[base + i] = 0n;
        }
      }
    }

    return { inputIds, attentionMask, batchSize, seqLen };
  }
}
