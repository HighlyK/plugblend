/**
 * Pure Three.js + `plugblend/three` `BlendLoader` example.
 * Demonstrates integrating `BlendLoader` (`extends THREE.Loader`) directly into any
 * existing Three.js render loop without using `PlugBlendScene`.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { applyColorManagement, BlendLoader } from 'plugblend/three';
import sceneBlendUrl from '../../../scene.blend?url';

const infoEl = document.getElementById('info') as HTMLDivElement;

// 1. Standard Three.js setup (owned entirely by your app)
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.AgXToneMapping;
document.body.appendChild(renderer.domElement);

const threeScene = new THREE.Scene();
threeScene.background = new THREE.Color(0x0f172a);

const pmrem = new THREE.PMREMGenerator(renderer);
const envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
threeScene.environment = envRT.texture;
threeScene.environmentIntensity = 0.8;
pmrem.dispose();

threeScene.add(new THREE.HemisphereLight(0xdcebff, 0x1e293b, 0.75));
const keyLight = new THREE.DirectionalLight(0xfff5e6, 1.5);
keyLight.position.set(8, 12, 9);
threeScene.add(keyLight);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 1000);
camera.position.set(-5, 3, 6);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

// 2. Load native `.blend` directly via `BlendLoader` (`extends THREE.Loader`)
const loader = new BlendLoader();
const result = await loader.loadAsync(sceneBlendUrl, (progress) => {
  if (progress.total > 0) {
    const pct = Math.round((progress.loaded / progress.total) * 100);
    infoEl.textContent = `PlugBlend BlendLoader: ${pct}%`;
  }
});

// Mount standard THREE.Group directly into your Three.js scene
threeScene.add(result.scene);

// Apply the .blend file's native Color Management (AgX / Filmic / EV)
const activeBlendScene = result.parsed.scenes[result.parsed.activeSceneIndex];
applyColorManagement(renderer, activeBlendScene.colorManagement);

// Frame the loaded model automatically
const box = new THREE.Box3().setFromObject(result.scene);
const center = box.getCenter(new THREE.Vector3());
const size = box.getSize(new THREE.Vector3());
const radius = Math.max(0.5, size.length() * 0.5);
controls.target.copy(center);
camera.position.set(center.x - radius * 1.4, center.y + radius * 0.65, center.z + radius * 1.4);
controls.update();

// Play any native THREE.AnimationClips extracted from Blender F-Curves
let mixer: THREE.AnimationMixer | null = null;
if (result.animations.length > 0) {
  mixer = new THREE.AnimationMixer(result.scene);
  mixer.clipAction(result.animations[0]).play();
}

infoEl.textContent = `Loaded native .blend via plugblend/three (${result.usedWorker ? 'Web Worker' : 'Main Thread'}) · ${result.meshes.length} meshes · ${result.parsed.stats.triangleCount.toLocaleString()} tris · ${result.animations.length} clip(s)`;

// 3. Standard Three.js render loop
const clock = new THREE.Clock();
let rafId = 0;

function animate() {
  rafId = requestAnimationFrame(animate);
  const dt = clock.getDelta();
  controls.update();
  mixer?.update(dt);
  renderer.render(threeScene, camera);
}
animate();

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

window.addEventListener('beforeunload', () => {
  cancelAnimationFrame(rafId);
  result.dispose();
  loader.dispose();
  controls.dispose();
  envRT.dispose();
  renderer.dispose();
});
