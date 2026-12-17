import type { Plugin } from "vite";

export interface DittliTTSPluginOptions {
  /** Directory under Vite's `base`. Default "tts", the library's default `assetBase`. */
  dir?: string;
  /** Send COOP/COEP from the dev and preview servers so the engine can use threads. Default false. */
  isolation?: boolean;
}

export default function dittliTTS(options?: DittliTTSPluginOptions): Plugin;
