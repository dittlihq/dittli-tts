import { registerLanguagePack } from "@dittli/tts-core/internal";
import { graphemeToPhonemeDE } from "./g2p_de.js";

const PREFIX = "de/";

export const dePack = {
  language: "de",
  g2p: graphemeToPhonemeDE,
  assets: {
    metadata: `${PREFIX}metadata.json`,
    model: `${PREFIX}model.weights`,
  },
};

registerLanguagePack(dePack);

export { graphemeToPhonemeDE };
