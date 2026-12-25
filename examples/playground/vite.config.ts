import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import { plugblend } from '../../src/vite/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '../..');

const LOCAL_DEMO_BLENDS = [
  {
    key: 'splash52',
    file: 'blender-5.2-splash.blend',
    label: 'Blender 5.2 Lion Splash (135MB · 9 Hair Curve Fur Systems & Rigify Pose)',
  },
  {
    key: 'rain',
    file: 'rain_v3.4.blend',
    label: 'Rain v3.4 Character Rig (Blender 5.02 · 18 Skinned Meshes & 19 Actions)',
  },
  {
    key: 'moss',
    file: 'tree_leaves_moss_geo-nodes-demo.blend',
    label: 'Oak Tree, Leaves & Moss (Blender 3.0 · GeoNodes & Surface Nets)',
  },
  {
    key: 'fluid',
    file: 'fluid-simulation_flip_vs_apic_solver.blend',
    label: 'Liquid FLIP vs APIC (Blender 2.92 · Fluid Solver)',
  },
  {
    key: 'lava',
    file: 'lava_fluid-viscosity-demo.blend',
    label: 'Molten Lava Viscosity (Blender 2.92 · Fluid & 15 Effectors)',
  },
  {
    key: 'flower',
    file: 'repeat_zone_flower_by_MiRA.blend',
    label: 'Blooming Rose (Blender 4.0 · GeoNodes Repeat Zone)',
  },
  {
    key: 'pudding',
    file: 'jiggly_pudding.blend',
    label: 'Jiggly Pudding (Blender 3.6 · GeoNodes Simulation Zone)',
  },
  {
    key: 'cloth',
    file: 'cloth_tear_space_fabric.blend',
    label: 'Space Fabric Cloth Tear (Blender 5.2 · GeoNodes)',
  },
  {
    key: 'diorama',
    file: 'cube_diorama.blend',
    label: 'Cube Diorama (Blender 3.0 · Modifiers & Packed Tex)',
  },
  {
    key: 'splash33',
    file: 'blender-3.3-splash.blend',
    label: 'Blender 3.3 Splash (81MB · 47 SimpleDeform & 47K Particles)',
  },
  {
    key: 'splash53',
    file: 'blender-5.3-splash.blend',
    label: 'Blender 5.3 Splash (321MB -> 1.73GB · Seekable Zstd)',
  },
];

/**
 * Dev-only middleware serving gitignored local demo `.blend` files on demand
 * without ever copying hundreds of MB into production `dist/` bundles.
 */
function localDemoBlendsPlugin(): Plugin {
  return {
    name: 'plugblend-local-demo-blends',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const url = req.url ?? '';
        if (url === '/__local_blends__') {
          const available = LOCAL_DEMO_BLENDS.filter((item) =>
            fs.existsSync(path.join(repoRoot, item.file)),
          ).map((item) => ({
            ...item,
            url: `/__local_blends__/${encodeURIComponent(item.file)}`,
            sizeBytes: fs.statSync(path.join(repoRoot, item.file)).size,
          }));
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify(available));
          return;
        }
        if (url.startsWith('/__local_blends__/')) {
          const requested = decodeURIComponent(url.slice('/__local_blends__/'.length).split('?')[0]);
          const match = LOCAL_DEMO_BLENDS.find((item) => item.file === requested);
          if (!match) {
            res.statusCode = 404;
            res.end('Not found');
            return;
          }
          const absPath = path.join(repoRoot, match.file);
          if (!fs.existsSync(absPath)) {
            res.statusCode = 404;
            res.end('Not found');
            return;
          }
          const stat = fs.statSync(absPath);
          res.setHeader('Content-Type', 'application/octet-stream');
          res.setHeader('Content-Length', String(stat.size));
          res.setHeader('Cache-Control', 'no-store');
          fs.createReadStream(absPath).pipe(res);
          return;
        }
        next();
      });
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [plugblend(), localDemoBlendsPlugin()],
  resolve: {
    alias: [
      { find: 'plugblend/core', replacement: path.resolve(repoRoot, 'src/core/index.ts') },
      { find: 'plugblend/three', replacement: path.resolve(repoRoot, 'src/three/index.ts') },
      { find: 'plugblend/vite', replacement: path.resolve(repoRoot, 'src/vite/index.ts') },
      { find: 'plugblend/performance', replacement: path.resolve(repoRoot, 'src/performance/index.ts') },
      { find: 'plugblend/controls', replacement: path.resolve(repoRoot, 'src/controls/index.ts') },
      { find: 'plugblend/extensions', replacement: path.resolve(repoRoot, 'src/extensions/index.ts') },
      { find: 'plugblend', replacement: path.resolve(repoRoot, 'src/index.ts') },
    ],
  },
  server: {
    port: 5173,
    fs: {
      allow: [repoRoot],
    },
  },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 1200,
  },
});
