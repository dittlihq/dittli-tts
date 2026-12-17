import type { LanguageCode, LanguagePack } from "./index";

export const _LANG_REGISTRY: Map<string, LanguagePack>;

export function registerLanguagePack(pack: LanguagePack): void;

export function _getLanguagePack(lang: LanguageCode): LanguagePack | undefined;

export function _normalizeLanguage(tag: string): string;

export function _resolveAsset(base: string, rel: string): string;

export function _fetchOk(url: string, signal?: AbortSignal): Promise<Response>;

export function _abortError(signal?: AbortSignal): Error;

/** IEEE 754 half (little-endian Uint16Array) -> Float32Array. */
export function float16ToFloat32(halves: Uint16Array): Float32Array;

export type { LanguageCode, LanguagePack };
