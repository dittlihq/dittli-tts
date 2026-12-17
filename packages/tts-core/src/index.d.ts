export type LanguageCode = string;

export interface AssetProgressEvent {
  asset: "model" | "metadata" | "cmudict" | "g2p_model";
  language?: string;
  loaded: number;
  total: number;
}

export interface AssetLayout {
  /**
   * URL prefix of the language assets and the engine. Default "/tts/", where the Vite plugin
   * (`@dittli/tts-core/vite`) and `npx dittli-tts-assets public/tts` put them.
   */
  assetBase?: string;
  /** Directory with the engine files (`tts-core/engine/`). Defaults to `${assetBase}engine/`. */
  engineBase?: string;
}

export interface DittliTTSOptions extends AssetLayout {
  /** Primary language. Accepts "de", "de-DE", "en-US", etc. */
  language: LanguageCode;
  /**
   * Engine threads. Used only when the page is cross-origin isolated (COOP/COEP headers);
   * otherwise the engine runs single-threaded. Default: min(4, cores - 1).
   */
  threads?: number;
  /** Default false. When true, a failed warm-up is logged with console.warn. */
  verbose?: boolean;
  /** Per-asset download progress. */
  onProgress?: (e: AssetProgressEvent) => void;
  /** Default false. When true, init() skips the warm-up (and the engine's one-time tile tuning). */
  skipWarmup?: boolean;
  /** Explicit language packs (alternative to side-effect imports). */
  packs?: LanguagePack[];
  /**
   * Custom pronunciations per language, e.g. `{ de: { PAW: "Pa" } }`.
   * Whole-word, case-insensitive text replacements applied before G2P.
   */
  lexicon?: Record<string, Lexicon>;
}

/** `{ [word or phrase]: replacement in the language's spelling }`. */
export type Lexicon = Record<string, string>;

export interface SpeakOptions {
  /** Override the instance's primary language for this call. */
  language?: LanguageCode;
  /** Cancels asset fetches and synthesis; a run already computing finishes in the background. */
  signal?: AbortSignal;
  /** 0.25 to 4, default 1. */
  speed?: number;
  /** Voice key or name, any case. */
  speaker?: string;
  /** Extra custom pronunciations for this call; override the instance's on the same key. */
  lexicon?: Lexicon;
}

export interface RuntimeInfo {
  /** Engine build in use, e.g. "dittli-mt-relaxed.wasm". */
  build: string;
  threads: number;
  /** Fused multiply-add (relaxed SIMD) in use. */
  relaxed: boolean;
  /** The page is cross-origin isolated; without it the engine runs on one thread. */
  isolated: boolean;
}

export interface VoiceInfo {
  key: string;
  name?: string;
  description?: string;
}

export interface DecodedAudio {
  samples: Float32Array;
  sampleRate: number;
}

/** One run of `stream()`: about a sentence of audio, ready to play. */
export interface AudioRun extends DecodedAudio {
  /** Samples of silence that go before this run (0 for the first). */
  gap: number;
  index: number;
  /** Phoneme count of every run of the text, known before the first is synthesised. */
  phonemes: number[];
  /** Synthesis time of this run. */
  ms: number;
}

export interface VoiceEntry extends VoiceInfo {
  /** Relative path under `assetBase`: style table, [style_rows, style_dim] row-major. */
  file: string;
  dtype: "float16" | "float32";
}

export interface ModelMetadata {
  architecture: "dittli2";
  language: string;
  sample_rate: number;
  vocab: Record<string, number>;
  end_token: number;
  gap_seconds?: number;
  style_dim: number;
  style_rows: number;
  default_voice?: string;
  voices: VoiceEntry[];
}

/** Phoneme strings, one model run each. */
export interface G2PResult {
  chunks: string[];
}

export interface G2PPrepareOptions {
  assetBase: string;
  signal?: AbortSignal;
  onProgress?: (e: AssetProgressEvent) => void;
}

export type G2PFunction = ((
  text: string,
  opts?: { vocab?: Record<string, number> },
) => G2PResult) & {
  /** Loader for assets that should be fetched on first use. */
  prepare?: (opts: G2PPrepareOptions) => Promise<void>;
};

export interface LanguagePack {
  language: LanguageCode;
  g2p: G2PFunction;
  /** Relative paths under `assetBase`. */
  assets: { metadata: string; model: string };
}

export class AudioContextLockedError extends Error {
  readonly name: "AudioContextLockedError";
}

export class DittliTTS {
  constructor(opts: DittliTTSOptions);

  init(): Promise<void>;
  loadLanguage(language: LanguageCode, opts?: { signal?: AbortSignal }): Promise<void>;
  synthesize(text: string, opts?: SpeakOptions): Promise<DecodedAudio>;
  /** Runs as they are synthesised; joined with their gaps they equal `synthesize()`. */
  stream(text: string, opts?: SpeakOptions): AsyncGenerator<AudioRun>;
  /** Starts playing at the first run; later runs follow sample-accurately. */
  play(text: string, opts?: SpeakOptions): Promise<void>;
  /** Set (or with null, clear) the custom pronunciations of a language. */
  setLexicon(language: LanguageCode, entries: Lexicon | null): void;
  /** Voices of a loaded language. */
  voices(language?: LanguageCode): VoiceInfo[];
  /** How a loaded language runs. */
  runtime(language?: LanguageCode): RuntimeInfo;
  stop(): void;
  dispose(): Promise<void>;

  static preloadWhenIdle(opts: DittliTTSOptions): Promise<DittliTTS>;
}

/** Build a WAV file (Float32 → 16-bit PCM) and return its bytes. */
export function floatToWav(samples: Float32Array, sampleRate: number): Uint8Array;

export default DittliTTS;
