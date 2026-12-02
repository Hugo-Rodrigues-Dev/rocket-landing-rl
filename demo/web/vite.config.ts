import { defineConfig } from "vite";

// base relative : le dossier dist/ se sert depuis n'importe quel chemin (GitHub Pages, clé USB…).
// Le transcodeur des textures KTX2 est référencé par three via import.meta.url : Vite le copie tout seul.
export default defineConfig({
  base: "./",
  build: { target: "es2022", chunkSizeWarningLimit: 1500 },
});
