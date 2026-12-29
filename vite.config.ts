import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";
import { readinessMiddleware } from "./desktop/readiness.mjs";

const folder = (relative: string) => fileURLToPath(new URL(relative, import.meta.url));

export default defineConfig({
  root: folder("./app/"),
  publicDir: folder("./public/"),
  envDir: false,
  build: {
    outDir: folder("./dist/client/"),
    emptyOutDir: true,
    assetsInlineLimit: 0,
  },
  server: {
    host: "127.0.0.1",
    port: 3000,
    strictPort: true,
    cors: false,
    fs: {
      strict: true,
      allow: [folder("./app/"), folder("./node_modules/")],
      deny: [
        ".env", ".env.*", "*.{crt,pem,key,p12,pfx,cer,der}", ".npmrc", ".yarnrc.yml",
        "**/.git/**", "**/.data/**", "**/.venv/**", "**/.tools/**",
        "**/*.sqlite3*", "**/*.log",
      ],
    },
  },
  plugins: [{
    name: "resonant-readiness",
    configureServer(server) {
      server.middlewares.use(readinessMiddleware(process.env.RESONANT_LAUNCH_TOKEN));
    },
  }],
});
