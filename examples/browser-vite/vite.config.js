import dittliTTS from "@dittli/tts-core/vite";
import { defineConfig } from "vite";

// The plugin serves the engine and the installed packs' assets at /tts/ and
// copies them into the build. `isolation` sends COOP/COEP from the dev and
// preview servers so the engine can use threads; without it, one thread.
export default defineConfig({
  plugins: [dittliTTS({ isolation: true })],
});
