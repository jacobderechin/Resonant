import js from "@eslint/js";
import { defineConfig, globalIgnores } from "eslint/config";
import hooks from "eslint-plugin-react-hooks";
import globals from "globals";
import ts from "typescript-eslint";

export default defineConfig([
  globalIgnores([".data/**", ".pnpm-store/**", ".tools/**", ".venv/**", ".vinext/**", "dist/**", "work/**"]),
  { files: ["**/*.{js,mjs,cjs}"], extends: [js.configs.recommended], languageOptions: { globals: globals.node } },
  { files: ["**/*.{ts,tsx}"], extends: [ts.configs.recommended] },
  {
    files: ["app/**/*.tsx"],
    extends: [hooks.configs.flat.recommended],
    rules: { "react-hooks/set-state-in-effect": "off" },
  },
]);
