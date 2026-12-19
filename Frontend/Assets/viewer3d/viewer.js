import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/addons/controls/OrbitControls.js';
import { GLTFLoader } from './vendor/addons/loaders/GLTFLoader.js';
import { STLLoader } from './vendor/addons/loaders/STLLoader.js';
import { EffectComposer } from './vendor/addons/postprocessing/EffectComposer.js';
import { RenderPass } from './vendor/addons/postprocessing/RenderPass.js';
import { SSAOPass } from './vendor/addons/postprocessing/SSAOPass.js';
import { OutputPass } from './vendor/addons/postprocessing/OutputPass.js';

let pyBridge = null;
if (window.qt && window.qt.webChannelTransport && typeof QWebChannel !== 'undefined') {
  new QWebChannel(window.qt.webChannelTransport, (channel) => {
    pyBridge = channel.objects.viewportBridge || null;
    if (pyBridge && typeof pyBridge.onViewportReady === 'function') {
      pyBridge.onViewportReady(JSON.stringify({ ready: true }));
    }
  });
}

const rootEl = document.getElementById('viewport-root') || document.body;
const labelsLayer = document.getElementById('labels-layer') || rootEl;
const errorOverlayEl = document.getElementById('error-overlay');
const errorStageEl = document.getElementById('error-overlay-stage');
const errorDetailEl = document.getElementById('error-overlay-detail');
const cutawayRange = document.getElementById('cutaway-range');
const partInfoEl = document.getElementById('part-info');
const measureBtn = document.getElementById('btn-measure');

function hideErrorOverlay() {
  if (!errorOverlayEl) return;
  errorOverlayEl.classList.remove('visible');
  if (errorStageEl) errorStageEl.textContent = '';
  if (errorDetailEl) errorDetailEl.textContent = '';
}

function showErrorOverlay(stage, detail, url = '') {
  if (!errorOverlayEl) return;
  if (errorStageEl) errorStageEl.textContent = stage ? `[${stage}]` : '[Error]';
  if (errorDetailEl) errorDetailEl.textContent = url ? `${detail || ''} (${url})` : (detail || '');
  errorOverlayEl.classList.add('visible');
}

const viewState = {
  explode: 0.0,
  wireframe: false,
  labels: true,
  edges: false,
  ortho: false,
  blueprint: false,
  camera: 'iso',
  paused: false,
};

function emitViewStateChanged() {
  if (!pyBridge || typeof pyBridge.onViewStateSynced !== 'function') return;
  try {
    pyBridge.onViewStateSynced(JSON.stringify({
      explode: viewState.explode,
      wireframe: viewState.wireframe,
      labels: viewState.labels,
      edges: viewState.edges,
      ortho: viewState.ortho,
      blueprint: viewState.blueprint,
      camera: viewState.camera,
      paused: viewState.paused,
    }));
  } catch (err) { /* bridge gone during shutdown */ }
}

function emitViewportError(stage, detail, url = '') {
  showErrorOverlay(stage, detail, url);
}

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.localClippingEnabled = true;
renderer.setSize(rootEl.clientWidth || window.innerWidth, rootEl.clientHeight || window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio || 1);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
rootEl.insertBefore(renderer.domElement, rootEl.firstChild);

const scene = new THREE.Scene();
scene.background = new THREE.Color('#0a1526');

const camera = new THREE.PerspectiveCamera(45, (rootEl.clientWidth || 800) / (rootEl.clientHeight || 600), 0.1, 2000);
camera.position.set(6, 5, 8);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.9;

const hemiLight = new THREE.HemisphereLight(0xffffff, 0x9a9aa5, 0.5);
scene.add(hemiLight);
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.02;
sun.shadow.radius = 4;
scene.add(sun);

const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(200, 200),
  new THREE.MeshStandardMaterial({ color: 0x33404e, roughness: 0.95 })
);
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.01;
ground.receiveShadow = true;
scene.add(ground);

const cutPlane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1e6);

let composer = null;
let ssaoPass = null;
function setupComposer() {
  try {
    composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));
    ssaoPass = new SSAOPass(scene, camera, rootEl.clientWidth || 800, rootEl.clientHeight || 600);
    composer.addPass(ssaoPass);
    composer.addPass(new OutputPass());
    composer.setSize(rootEl.clientWidth || 800, rootEl.clientHeight || 600);
  } catch (err) {
    composer = null;
    ssaoPass = null;
  }
}
setupComposer();

function makeRng(seed) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

function shade(hex, f) {
  const n = parseInt(hex.slice(1), 16);
  const r = Math.min(255, ((n >> 16) & 255) * f);
  const g = Math.min(255, ((n >> 8) & 255) * f);
  const b = Math.min(255, (n & 255) * f);
  return `rgb(${r | 0},${g | 0},${b | 0})`;
}

const texCache = new Map();

function paintWood(ctx, bctx, w, h, base) {
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, w, h);
  bctx.fillStyle = '#808080';
  bctx.fillRect(0, 0, w, h);
  const rng = makeRng(11);
  const planks = 5;
  const pw = w / planks;
  for (let i = 0; i < planks; i++) {
    ctx.fillStyle = shade(base, 0.72 + rng() * 0.52);
    ctx.fillRect(i * pw, 0, pw, h);
    ctx.strokeStyle = 'rgba(45,25,10,0.45)';
    for (let g = 0; g < 20; g++) {
      ctx.lineWidth = 0.6 + rng();
      const gx = i * pw + rng() * pw;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.bezierCurveTo(gx + (rng() - 0.5) * 8, h * 0.33, gx + (rng() - 0.5) * 8, h * 0.66, gx + (rng() - 0.5) * 5, h);
      ctx.stroke();
    }
    ctx.fillStyle = 'rgba(25,14,6,0.65)';
    ctx.fillRect(i * pw - 1, 0, 2, h);
    bctx.fillStyle = '#404040';
    bctx.fillRect(i * pw - 1, 0, 2, h);
  }
}

function paintStucco(ctx, bctx, w, h, base) {
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, w, h);
  const rng = makeRng(23);
  for (let i = 0; i < 2600; i++) {
    const f = 0.9 + rng() * 0.2;
    ctx.fillStyle = shade(base, f).replace('rgb', 'rgba').replace(')', ',0.35)');
    ctx.beginPath();
    ctx.arc(rng() * w, rng() * h, rng() * 2.4 + 0.6, 0, 7);
    ctx.fill();
  }
}

function paintShingles(ctx, bctx, w, h, base) {
  ctx.fillStyle = shade(base, 0.7);
  ctx.fillRect(0, 0, w, h);
  const rng = makeRng(31);
  const rows = 8, cols = 8;
  const rh = h / rows, cw = w / cols;
  for (let r = 0; r < rows; r++) {
    const off = (r % 2) * cw / 2;
    for (let c = -1; c < cols; c++) {
      const x = c * cw + off, y = r * rh;
      ctx.fillStyle = shade(base, 0.68 + rng() * 0.56);
      ctx.fillRect(x + 1, y + 1, cw - 2, rh - 2);
      ctx.fillStyle = 'rgba(0,0,0,0.5)';
      ctx.fillRect(x + 1, y + rh - 4, cw - 2, 3);
    }
  }
}

function paintConcrete(ctx, bctx, w, h, base) {
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, w, h);
  const rng = makeRng(47);
  for (let i = 0; i < 1800; i++) {
    const f = 0.88 + rng() * 0.26;
    ctx.fillStyle = shade(base, f).replace('rgb', 'rgba').replace(')', ',0.4)');
    ctx.beginPath();
    ctx.arc(rng() * w, rng() * h, rng() * 1.6 + 0.4, 0, 7);
    ctx.fill();
  }
}

function paintBrick(ctx, bctx, w, h, base) {
  ctx.fillStyle = shade(base, 0.55);
  ctx.fillRect(0, 0, w, h);
  const rng = makeRng(59);
  const rows = 10, bw = w / 5, bh = h / rows;
  for (let r = 0; r < rows; r++) {
    const off = (r % 2) * bw / 2;
    for (let c = -1; c < 5; c++) {
      const x = c * bw + off, y = r * bh;
      ctx.fillStyle = shade(base, 0.82 + rng() * 0.36);
      ctx.fillRect(x + 1.5, y + 1.5, bw - 3, bh - 3);
    }
  }
}

const PAINTERS = { wood: paintWood, stucco: paintStucco, shingles: paintShingles, concrete: paintConcrete, brick: paintBrick };

function proceduralTexture(m) {
  const key = m.texture + '|' + m.color;
  if (texCache.has(key)) return texCache.get(key);
  const w = 256, h = 256;
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const b = document.createElement('canvas');
  b.width = w; b.height = h;
  const painter = PAINTERS[m.texture];
  if (painter) painter(c.getContext('2d'), b.getContext('2d'), w, h, m.color || '#888888');
  const out = {};
  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  out.map = map;
  out.bumpMap = new THREE.CanvasTexture(b);
  texCache.set(key, out);
  return out;
}

function boxProjectUVs(geom, scale, swap) {
  const pos = geom.attributes.position;
  const idx = geom.index;
  const triCount = (idx ? idx.count : pos.count);
  const uv = new Float32Array(pos.count * 2);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  const ab = new THREE.Vector3(), ac = new THREE.Vector3(), n = new THREE.Vector3();
  for (let i = 0; i < triCount; i += 3) {
    const i0 = idx ? idx.getX(i) : i;
    const i1 = idx ? idx.getX(i + 1) : i + 1;
    const i2 = idx ? idx.getX(i + 2) : i + 2;
    a.fromBufferAttribute(pos, i0);
    b.fromBufferAttribute(pos, i1);
    c.fromBufferAttribute(pos, i2);
    ab.subVectors(b, a);
    ac.subVectors(c, a);
    n.crossVectors(ab, ac);
    const ax = Math.abs(n.x), ay = Math.abs(n.y), az = Math.abs(n.z);
    for (const [vi, v] of [[i0, a], [i1, b], [i2, c]]) {
      let u, v2;
      if (ax >= ay && ax >= az) { u = v.z; v2 = v.y; }
      else if (ay >= az) { u = v.x; v2 = v.z; }
      else { u = v.x; v2 = v.y; }
      if (swap) { const t = u; u = v2; v2 = t; }
      uv[vi * 2] = u * scale;
      uv[vi * 2 + 1] = v2 * scale;
    }
  }
  geom.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
}

function grassTexture(color) {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const ctx = c.getContext('2d');
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, 256, 256);
  const rng = makeRng(7);
  for (let i = 0; i < 1200; i++) {
    ctx.fillStyle = rng() < 0.5 ? 'rgba(85,125,55,0.3)' : 'rgba(150,180,100,0.25)';
    ctx.beginPath();
    ctx.arc(rng() * 256, rng() * 256, rng() * 2.5 + 0.8, 0, 7);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(10, 10);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function skyTexture(top, bottom) {
  const c = document.createElement('canvas');
  c.width = 2; c.height = 256;
  const ctx = c.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, 0, 256);
  g.addColorStop(0, top);
  g.addColorStop(0.55, bottom);
  g.addColorStop(1, bottom);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 2, 256);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function skyEquirect(top, bottom, sunAzDeg, sunElDeg) {
  const w = 512, h = 256;
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, top);
  g.addColorStop(0.6, bottom);
  g.addColorStop(1, '#8a977a');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
  const u = (((sunAzDeg - 90) % 360) + 360) % 360 / 360;
  const v = 1 - Math.min(Math.max(sunElDeg / 90, 0.02), 0.98);
  const x = u * w, y = v * h;
  const rg = ctx.createRadialGradient(x, y, 0, x, y, 70);
  rg.addColorStop(0, 'rgba(255,250,235,1)');
  rg.addColorStop(0.3, 'rgba(255,240,205,0.55)');
  rg.addColorStop(1, 'rgba(255,240,205,0)');
  ctx.fillStyle = rg;
  ctx.fillRect(x - 80, y - 80, 160, 160);
  const tex = new THREE.CanvasTexture(c);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const treeGeoCache = {};
const treeMatCache = {};
function treeGeo(key, make) { return treeGeoCache[key] || (treeGeoCache[key] = make()); }
function treeMat(color) {
  return treeMatCache[color] || (treeMatCache[color] = new THREE.MeshStandardMaterial({ color, roughness: 0.9 }));
}
function pineTree(rng) {
  const g = new THREE.Group();
  const trunk = new THREE.Mesh(treeGeo('pine_trunk', () => new THREE.CylinderGeometry(0.09, 0.14, 0.7, 6)), treeMat(0x6b4a2f));
  trunk.position.y = 0.35;
  g.add(trunk);
  let y = 0.7;
  let tier = 0;
  for (const [r, h] of [[0.75, 1.1], [0.55, 0.9], [0.35, 0.7]]) {
    const cone = new THREE.Mesh(treeGeo('pine_cone' + tier, () => new THREE.ConeGeometry(r, h, 7)), treeMat(rng() < 0.5 ? 0x3e6b35 : 0x4a7a3c));
    cone.position.y = y + h / 2;
    g.add(cone);
    y += h * 0.55;
    tier++;
  }
  return g;
}
function blobTree(rng) {
  const g = new THREE.Group();
  const trunk = new THREE.Mesh(treeGeo('blob_trunk', () => new THREE.CylinderGeometry(0.1, 0.16, 1.0, 6)), treeMat(0x7a5636));
  trunk.position.y = 0.5;
  g.add(trunk);
  const leaf = treeMat(rng() < 0.5 ? 0x5d8a42 : 0x6f9a4b);
  let i = 0;
  for (const [dx, dy, dz, r] of [[0, 1.6, 0, 0.85], [0.45, 1.25, 0.2, 0.55], [-0.4, 1.35, -0.25, 0.6]]) {
    const blob = new THREE.Mesh(treeGeo('blob_' + i, () => new THREE.IcosahedronGeometry(r, 1)), leaf);
    blob.position.set(dx, dy, dz);
    g.add(blob);
    i++;
  }
  return g;
}

const envGroup = new THREE.Group();
scene.add(envGroup);

function clearEnvironment() {
  while (envGroup.children.length) {
    const child = envGroup.children.pop();
    child.traverse((o) => {
      if (o.isMesh) o.geometry.dispose();
    });
  }
}

function addEnvironment(envCfg, bbox) {
  clearEnvironment();
  const skyTop = (envCfg && envCfg.sky_top) || '#5aa7e0';
  const skyBottom = (envCfg && envCfg.sky_bottom) || '#dfe7ef';
  const grass = envCfg && envCfg.grass;

  scene.background = skyTexture(skyTop, skyBottom);
  scene.fog = new THREE.Fog(skyBottom, 70, 170);
  if (grass) {
    ground.material.map = grassTexture(grass);
    ground.material.color = new THREE.Color(0xffffff);
    ground.material.needsUpdate = true;
  } else {
    ground.material.map = null;
    ground.material.needsUpdate = true;
  }

  const rng = makeRng(42);
  const n = (envCfg && envCfg.trees) || 0;
  if (n <= 0) return;
  const cx = (bbox.min.x + bbox.max.x) / 2;
  const cz = (bbox.min.z + bbox.max.z) / 2;
  const rad = Math.max(bbox.max.x - bbox.min.x, bbox.max.z - bbox.min.z, 1);
  for (let i = 0; i < n; i++) {
    const ang = rng() * Math.PI * 2;
    const dist = rad * 0.85 + rng() * rad * 1.5;
    const tree = rng() < 0.55 ? pineTree(rng) : blobTree(rng);
    tree.position.set(cx + Math.cos(ang) * dist, 0, cz + Math.sin(ang) * dist);
    tree.rotation.y = rng() * Math.PI * 2;
    tree.scale.setScalar(0.8 + rng() * 1.1);
    tree.traverse((o) => { if (o.isMesh) o.castShadow = true; });
    envGroup.add(tree);
  }
}

function applyLights(lights, envCfg) {
  const l = lights || {};
  const az = THREE.MathUtils.degToRad(l.sun_azimuth_deg !== undefined ? l.sun_azimuth_deg : 45);
  const el = THREE.MathUtils.degToRad(l.sun_elevation_deg !== undefined ? l.sun_elevation_deg : 55);
  sun.position.set(Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)).multiplyScalar(30);
  sun.intensity = l.sun_intensity !== undefined ? l.sun_intensity : 2.2;
  hemiLight.intensity = l.hemisphere_intensity !== undefined ? l.hemisphere_intensity : 0.5;
  renderer.toneMappingExposure = (envCfg && envCfg.exposure !== undefined) ? envCfg.exposure : 1.1;
  if (l.background_color && !(envCfg && envCfg.sky_top)) {
    scene.background = new THREE.Color(l.background_color);
  }
  const pmrem = new THREE.PMREMGenerator(renderer);
  try {
    const prev = scene.environment;
    scene.environment = pmrem.fromEquirectangular(
      skyEquirect(
        (envCfg && envCfg.sky_top) || '#5aa7e0',
        (envCfg && envCfg.sky_bottom) || '#dfe7ef',
        l.sun_azimuth_deg || 45,
        l.sun_elevation_deg || 55
      )
    ).texture;
    if (prev && prev.dispose) prev.dispose();
  } catch (err) { /* keep plain background */ }
  pmrem.dispose();
}

function resolveMaterialName(obj, mats) {
  let name = obj.name;
  let node = obj.parent;
  while (node && !mats[name]) { name = node.name; node = node.parent; }
  return mats[name] ? name : null;
}

const partMaterials = new Map();

function applyMaterials(rootObj, mats, envIntensity) {
  partMaterials.clear();
  if (!mats) return;
  rootObj.traverse((o) => {
    if (!o.isMesh) return;
    const name = resolveMaterialName(o, mats);
    const m = name ? mats[name] : null;
    if (!m) return;
    if (!o.geometry.attributes.uv) {
      boxProjectUVs(o.geometry, 0.35 * (m.tex_scale || 1), !!m.uv_swap);
    }
    const p = {
      color: new THREE.Color(m.color),
      roughness: m.roughness !== undefined ? m.roughness : 0.85,
      metalness: m.metalness !== undefined ? m.metalness : 0.0,
      envMapIntensity: envIntensity,
      clippingPlanes: [cutPlane],
      clipShadows: true,
    };
    if (m.texture && PAINTERS[m.texture]) {
      const t = proceduralTexture(m);
      p.map = t.map;
      p.bumpMap = t.bumpMap;
      p.bumpScale = m.bump !== undefined ? m.bump : 0.02;
    }
    const mat = new THREE.MeshStandardMaterial(p);
    if (m.emissive) {
      mat.emissive = new THREE.Color(m.emissive);
      mat.emissiveIntensity = m.emissive_intensity !== undefined ? m.emissive_intensity : 1.5;
    }
    if (m.opacity !== undefined && m.opacity < 1) {
      mat.transparent = true;
      mat.opacity = m.opacity;
    }
    mat.wireframe = viewState.wireframe;
    o.material = mat;
    if (!partMaterials.has(name)) partMaterials.set(name, mat);
  });
}

let activeModelGroup = null;
let activeManifest = null;
let trackedParts = [];
let modelCenter = new THREE.Vector3();
let modelRadius = 1;
let modelBox = new THREE.Box3();

function buildTrackedParts(rootObj) {
  trackedParts = [];
  const seen = new Set();
  rootObj.traverse((o) => {
    if (!o.isMesh || !o.name) return;
    let name = o.name;
    let node = o.parent;
    while (node && !node.name) node = node.parent;
    if (node && node.name) name = node.name;
    if (seen.has(name)) return;
    seen.add(name);
    const box = new THREE.Box3().setFromObject(o);
    const center = box.getCenter(new THREE.Vector3());
    const explodeVec = center.clone().sub(modelCenter);
    if (explodeVec.lengthSq() < 1e-6) explodeVec.set(0, 1, 0);
    explodeVec.normalize();
    trackedParts.push({ id: name, object: rootObj.getObjectByName(name) || o, basePos: (rootObj.getObjectByName(name) || o).position.clone(), center, explodeVec, box });
  });
}

function updateExplode() {
  for (const p of trackedParts) {
    if (p.object) {
      p.object.position.copy(p.basePos).addScaledVector(p.explodeVec, viewState.explode * Math.max(1.0, modelRadius));
    }
  }
}

const labelNodes = [];
function clearLabels() {
  for (const el of labelNodes) el.remove();
  labelNodes.length = 0;
}

function rebuildLabels() {
  clearLabels();
  for (const p of trackedParts) {
    const el = document.createElement('div');
    el.className = 'part-label';
    el.textContent = p.id;
    labelsLayer.appendChild(el);
    labelNodes.push(el);
  }
}

const projVec = new THREE.Vector3();
function updateLabels() {
  if (!labelNodes.length) return;
  for (let i = 0; i < trackedParts.length; i++) {
    const p = trackedParts[i];
    const el = labelNodes[i];
    if (!viewState.labels || !p.object || !p.object.visible) {
      el.style.display = 'none';
      continue;
    }
    const center = p.object.position.clone().add(p.center.clone().sub(p.basePos));
    center.addScaledVector(p.explodeVec, 0.5);
    projVec.copy(center);
    projVec.y += modelRadius * 0.08;
    projVec.project(camera);
    if (projVec.z > 1 || projVec.z < -1) {
      el.style.display = 'none';
      continue;
    }
    el.style.display = 'block';
    el.style.left = `${(projVec.x * 0.5 + 0.5) * (rootEl.clientWidth || window.innerWidth)}px`;
    el.style.top = `${(-projVec.y * 0.5 + 0.5) * (rootEl.clientHeight || window.innerHeight)}px`;
  }
}

function applyRenderMode() {
  for (const mat of partMaterials.values()) {
    mat.wireframe = viewState.wireframe;
  }
}

const CAMERA_PRESETS = {
  iso: (r) => new THREE.Vector3(r * 1.4, r * 1.1, r * 1.4),
  front: (r) => new THREE.Vector3(0, r * 0.35, r * 2.2),
  top: (r) => new THREE.Vector3(0.001, r * 2.4, 0.001),
  side: (r) => new THREE.Vector3(r * 2.2, r * 0.35, 0),
};

function applyCameraPreset(name) {
  const make = CAMERA_PRESETS[name] || CAMERA_PRESETS.iso;
  camera.position.copy(modelCenter).add(make(modelRadius));
  controls.target.copy(modelCenter);
  controls.update();
  viewState.camera = CAMERA_PRESETS[name] ? name : 'iso';
}

function applySceneCamera(cfg) {
  const c = cfg || {};
  const az = THREE.MathUtils.degToRad(c.azimuth_deg !== undefined ? c.azimuth_deg : 35);
  const el = THREE.MathUtils.degToRad(Math.min(89, Math.max(1, c.elevation_deg !== undefined ? c.elevation_deg : 22)));
  const dist = modelRadius * 2.4 * (c.distance_factor !== undefined ? c.distance_factor : 1.0);
  camera.position.set(
    modelCenter.x + dist * Math.cos(el) * Math.sin(az),
    modelCenter.y + dist * Math.sin(el),
    modelCenter.z + dist * Math.cos(el) * Math.cos(az)
  );
  controls.target.copy(modelCenter);
  controls.update();
  viewState.camera = 'iso';
}

function disposeActiveModel() {
  if (activeModelGroup) {
    scene.remove(activeModelGroup);
    activeModelGroup.traverse((o) => {
      if (o.isMesh) {
        o.geometry.dispose();
        if (o.material && o.material.dispose) o.material.dispose();
      }
    });
    activeModelGroup = null;
  }
  activeManifest = null;
  trackedParts = [];
  clearLabels();
  clearMeasure();
  clearSelection();
  partMaterials.clear();
  partInfoEl.style.display = 'none';
}

function spawnPlaceholderCube() {
  const grp = new THREE.Group();
  grp.name = 'PlaceholderCubeGroup';
  const mat = new THREE.MeshStandardMaterial({ color: 0x38e8ff, metalness: 0.4, roughness: 0.4, clippingPlanes: [cutPlane] });
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.4, 1.4), mat);
  mesh.name = 'Placeholder Cube';
  grp.add(mesh);
  finalizeLoadedGroup(grp, null, true);
}

function configureSceneFromManifest(manifest) {
  const sceneCfg = (manifest && manifest.scene) || {};
  const envCfg = sceneCfg.environment || {};
  applyLights(sceneCfg.lights || {}, envCfg);
  const groundCfg = sceneCfg.ground || {};
  if (groundCfg.color) {
    ground.material.color = new THREE.Color(groundCfg.color);
    ground.material.map = null;
    ground.material.needsUpdate = true;
  }
  if (Array.isArray(sceneCfg.interior_lights)) {
    for (const p of sceneCfg.interior_lights) {
      const pl = new THREE.PointLight(0xffd9a0, 40, 0, 2);
      pl.position.set(p[0], p[2], -p[1]);
      envGroup.add(pl);
    }
  }
  return { envCfg, materials: sceneCfg.materials || {}, cameraCfg: sceneCfg.camera || null };
}

function finalizeLoadedGroup(group, manifest, placeholderFlag, overrides = {}) {
  disposeActiveModel();
  activeModelGroup = group;
  activeManifest = manifest || null;
  scene.add(activeModelGroup);

  Object.assign(
    viewState,
    { explode: 0.0, wireframe: false, labels: true, edges: false, ortho: false, blueprint: false, camera: 'iso', paused: false },
    overrides || {}
  );

  modelBox = new THREE.Box3().setFromObject(activeModelGroup);
  modelBox.getCenter(modelCenter);
  modelRadius = modelBox.getSize(new THREE.Vector3()).length() / 2 || 1;

  let envCfg = {};
  let materials = null;
  let cameraCfg = null;
  if (!placeholderFlag) {
    const cfg = configureSceneFromManifest(activeManifest);
    envCfg = cfg.envCfg;
    materials = cfg.materials;
    cameraCfg = cfg.cameraCfg;
  }

  activeModelGroup.traverse((o) => {
    if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; }
  });
  applyMaterials(activeModelGroup, materials, envCfg.env_intensity !== undefined ? envCfg.env_intensity : 1.0);
  addEnvironment(envCfg, modelBox);
  buildTrackedParts(activeModelGroup);
  rebuildLabels();

  if (ssaoPass) {
    ssaoPass.kernelRadius = Math.max(0.25, modelRadius * 0.05);
    ssaoPass.minDistance = 0.0008;
    ssaoPass.maxDistance = Math.max(0.05, modelRadius * 0.04);
  }

  if (cutawayRange) {
    cutawayRange.value = 0;
    cutPlane.constant = modelBox.max.x;
  }

  updateExplode();
  applyRenderMode();
  if (cameraCfg) applySceneCamera(cameraCfg);
  else applyCameraPreset(viewState.camera);
  controls.autoRotate = !viewState.paused;
  updateLabels();
  emitViewStateChanged();

  if (!placeholderFlag) hideErrorOverlay();
}

function loadModel(modelUrl, manifestUrl = null, overrides = {}) {
  if (!modelUrl) {
    emitViewportError('loadModel', 'No modelUrl provided.');
    spawnPlaceholderCube();
    return;
  }
  hideErrorOverlay();
  const manifestPromise = manifestUrl
    ? fetch(manifestUrl).then((r) => (r.ok ? r.json() : null)).catch(() => null)
    : Promise.resolve(null);

  manifestPromise.then((manifest) => {
    const lower = String(modelUrl.split('?')[0]).toLowerCase();
    if (lower.endsWith('.stl')) {
      new STLLoader().load(modelUrl, (geometry) => {
        geometry.computeVertexNormals();
        const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: 0xb8c4cc, roughness: 0.6, clippingPlanes: [cutPlane] }));
        mesh.name = modelUrl.split('/').pop().replace(/\.stl$/i, '');
        const grp = new THREE.Group();
        grp.name = mesh.name;
        grp.add(mesh);
        finalizeLoadedGroup(grp, manifest, false, overrides);
      }, undefined, () => {
        emitViewportError('loadModel', 'STL failed to load.', modelUrl);
        spawnPlaceholderCube();
      });
      return;
    }
    new GLTFLoader().load(modelUrl, (gltf) => {
      finalizeLoadedGroup(gltf.scene, manifest, false, overrides);
    }, undefined, () => {
      emitViewportError('loadModel', 'Model failed to load.', modelUrl);
      spawnPlaceholderCube();
    });
  });
}

function applyDeltaImmediate(delta, isInitialLoad = false) {
  if ('explode' in delta && typeof delta.explode === 'number') {
    viewState.explode = Math.max(0.0, Math.min(1.0, delta.explode));
    updateExplode();
  }
  if ('wireframe' in delta) {
    viewState.wireframe = Boolean(delta.wireframe);
    applyRenderMode();
  }
  if ('labels' in delta) {
    viewState.labels = Boolean(delta.labels);
  }
  if ('paused' in delta) {
    viewState.paused = Boolean(delta.paused);
    controls.autoRotate = !viewState.paused;
  }
  if (typeof delta.camera === 'string' && delta.camera) {
    applyCameraPreset(delta.camera);
  }
  emitViewStateChanged();
  if (!isInitialLoad && delta.snapshot === true) {
    captureSnapshot();
  }
}

function captureSnapshot() {
  try {
    const dataUrl = renderer.domElement.toDataURL('image/png');
    if (pyBridge && typeof pyBridge.onSnapshotCaptured === 'function') {
      pyBridge.onSnapshotCaptured(dataUrl, JSON.stringify({
        preset: activeManifest ? activeManifest.preset : null,
        explode: viewState.explode,
        wireframe: viewState.wireframe,
      }));
    }
  } catch (err) {
    emitViewportError('snapshot', String(err));
  }
}

function showError(kind, detail) {
  emitViewportError(kind, detail);
}

window.jarvisViewport = {
  loadModel,
  applyDelta: (delta) => { if (delta && typeof delta === 'object') applyDeltaImmediate(delta); },
  captureSnapshot,
  disposeActiveModel,
  showError,
  viewState,
};

const selectionBox = new THREE.Box3Helper(new THREE.Box3(), 0xffcc44);
selectionBox.visible = false;
scene.add(selectionBox);

function clearSelection() {
  selectionBox.visible = false;
  if (partInfoEl) partInfoEl.style.display = 'none';
}

function selectPart(obj) {
  let node = obj;
  while (node && !node.name) node = node.parent;
  if (!node || !trackedParts.length) { clearSelection(); return; }
  const tracked = trackedParts.find((p) => p.object === node) || trackedParts.find((p) => p.id === node.name);
  if (!tracked) { clearSelection(); return; }
  const box = new THREE.Box3().setFromObject(tracked.object);
  selectionBox.box.copy(box);
  selectionBox.visible = true;
  if (partInfoEl) {
    const size = box.getSize(new THREE.Vector3());
    const mats = (activeManifest && activeManifest.scene && activeManifest.scene.materials) || {};
    const m = mats[tracked.id];
    partInfoEl.textContent = `${tracked.id}\n${size.x.toFixed(2)} × ${size.y.toFixed(2)} × ${size.z.toFixed(2)} m` + (m && m.color ? `\ncolor ${m.color}` : '');
    partInfoEl.style.display = 'block';
  }
}

const measureState = { on: false, pts: [], markers: [], line: null };
const measureGroup = new THREE.Group();
scene.add(measureGroup);
const markerGeo = new THREE.SphereGeometry(1, 12, 8);
const markerMat = new THREE.MeshBasicMaterial({ color: 0xff5533 });

function clearMeasure() {
  for (const m of measureState.markers) measureGroup.remove(m);
  measureState.markers = [];
  if (measureState.line) { measureGroup.remove(measureState.line); measureState.line = null; }
  measureState.pts = [];
  if (measureBtn) measureBtn.classList.remove('active');
}

function addMeasurePoint(point) {
  const marker = new THREE.Mesh(markerGeo, markerMat);
  marker.scale.setScalar(Math.max(0.03, modelRadius * 0.012));
  marker.position.copy(point);
  measureGroup.add(marker);
  measureState.markers.push(marker);
  measureState.pts.push(point.clone());
  if (measureState.pts.length > 2) {
    clearMeasure();
    measureState.on = true;
    if (measureBtn) measureBtn.classList.add('active');
    addMeasurePoint(point);
    return;
  }
  if (measureState.pts.length === 2) {
    const geom = new THREE.BufferGeometry().setFromPoints(measureState.pts);
    measureState.line = new THREE.Line(geom, new THREE.LineBasicMaterial({ color: 0xff5533 }));
    measureGroup.add(measureState.line);
    if (partInfoEl) {
      partInfoEl.textContent = `measure\n${measureState.pts[0].distanceTo(measureState.pts[1]).toFixed(2)} m`;
      partInfoEl.style.display = 'block';
    }
  }
}

if (measureBtn) {
  measureBtn.addEventListener('click', () => {
    measureState.on = !measureState.on;
    measureBtn.classList.toggle('active', measureState.on);
    clearMeasure();
    if (measureState.on) measureState.on = true;
  });
}

if (cutawayRange) {
  cutawayRange.addEventListener('input', () => {
    const t = cutawayRange.value / 100;
    cutPlane.constant = modelBox.max.x - t * (modelBox.max.x - modelBox.min.x);
  });
}

let downPos = null;
renderer.domElement.addEventListener('pointerdown', (e) => {
  downPos = [e.clientX, e.clientY];
});
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!downPos || Math.hypot(e.clientX - downPos[0], e.clientY - downPos[1]) > 4) return;
  downPos = null;
  if (!activeModelGroup) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const pointer = new THREE.Vector2(
    ((e.clientX - rect.left) / rect.width) * 2 - 1,
    -((e.clientY - rect.top) / rect.height) * 2 + 1
  );
  const raycaster = new THREE.Raycaster();
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObject(activeModelGroup, true);
  if (measureState.on) {
    if (hits.length) addMeasurePoint(hits[0].point);
    return;
  }
  if (hits.length) selectPart(hits[0].object);
  else clearSelection();
});

window.addEventListener('resize', () => {
  const w = rootEl.clientWidth || window.innerWidth;
  const h = rootEl.clientHeight || window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  if (composer) composer.setSize(w, h);
});

renderer.setAnimationLoop(() => {
  controls.update();
  updateLabels();
  if (composer) composer.render();
  else renderer.render(scene, camera);
});
