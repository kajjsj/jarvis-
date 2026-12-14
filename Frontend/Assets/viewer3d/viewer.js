import * as THREE from './three.min.js';
import { OrbitControls } from './addons/controls/OrbitControls.js';
import { GLTFLoader } from './addons/loaders/GLTFLoader.js';
import { STLLoader } from './addons/loaders/STLLoader.js';

let pyBridge = null;
if (window.qt && window.qt.webChannelTransport && typeof QWebChannel !== 'undefined') {
  new QWebChannel(window.qt.webChannelTransport, (channel) => {
    pyBridge = channel.objects.viewportBridge || null;
    if (pyBridge && typeof pyBridge.onViewportReady === 'function') {
      pyBridge.onViewportReady(JSON.stringify({ ready: true }));
    }
  });
}

const rootEl = document.getElementById('viewport-root') || document.body || document.documentElement;
const labelsLayer = document.getElementById('labels-layer') || rootEl;
const errorOverlayEl = document.getElementById('error-overlay');
const errorStageEl = document.getElementById('error-overlay-stage');
const errorDetailEl = document.getElementById('error-overlay-detail');
const errorDismissBtn = document.getElementById('error-overlay-dismiss');

const getViewportSize = () => ({
  width: Math.max(1, rootEl.clientWidth || window.innerWidth || 800),
  height: Math.max(1, rootEl.clientHeight || window.innerHeight || 600)
});
const { width: initW, height: initH } = getViewportSize();

function hideErrorOverlay() {
  if (!errorOverlayEl) return;
  errorOverlayEl.classList.remove('visible');
  if (errorStageEl) errorStageEl.textContent = '';
  if (errorDetailEl) errorDetailEl.textContent = '';
}

function showErrorOverlay(stage, detail, url = '') {
  if (!errorOverlayEl) return;
  if (errorStageEl) {
    errorStageEl.textContent = stage ? `[${stage}]` : '[Error]';
  }
  if (errorDetailEl) {
    errorDetailEl.textContent = `${detail || 'Model load failed'}${url ? ` - ${url}` : ''}`;
  }
  errorOverlayEl.classList.add('visible');
}

function emitViewportError(stage, detail, url = '') {
  const message = `[viewer3d:${stage}] ${detail}${url ? ` (${url})` : ''}`;
  console.error(message);
  showErrorOverlay(stage, detail, url);
  if (pyBridge && typeof pyBridge.onViewportError === 'function') {
    try {
      pyBridge.onViewportError(JSON.stringify({ stage, detail: String(detail || ''), url }));
    } catch (bridgeError) {
      console.error('[viewer3d] Could not forward the error to the Qt bridge.', bridgeError);
    }
  }
}

if (errorDismissBtn) {
  errorDismissBtn.addEventListener('click', hideErrorOverlay);
}

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x050a14);

const camera = new THREE.PerspectiveCamera(45, initW / initH, 0.05, 500);
camera.position.set(4.5, 3.0, 5.5);

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(initW, initH);
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
rootEl.appendChild(renderer.domElement);

const DEFAULT_BG = 0x050a14;
const BLUEPRINT_BG = 0x1e3a6e;
const orthoCamera = new THREE.OrthographicCamera(-2, 2, 2, -2, 0.05, 500);
orthoCamera.position.set(4.5, 3.0, 5.5);
let activeCamera = camera;
const gridHelper = new THREE.GridHelper(20, 20, 0x6f9fd8, 0x2c4a7c);
gridHelper.visible = false;
scene.add(gridHelper);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

scene.add(new THREE.AmbientLight(0x9ac4e2, 0.85));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.7);
keyLight.position.set(8, 12, 9);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0x38e8ff, 0.65);
fillLight.position.set(-8, -5, -7);
scene.add(fillLight);

const gltfLoader = new GLTFLoader();
const stlLoader = new STLLoader();

let rafId = null;
let isLoading = false;
let userOrbitedDuringLoad = false;
let pendingActions = {};
let activeModelGroup = null;
let activeManifest = null;
let isPlaceholder = false;

// { id, label, object, basePos, explodeVec, labelEl }
let trackedParts = [];
const labelNodes = [];

const viewState = {
  explode: 0.0,
  wireframe: false,
  labels: true,
  edges: false,
  ortho: false,
  blueprint: false,
  camera: 'iso',
  paused: false
};

function emitViewStateChanged() {
  if (!pyBridge || typeof pyBridge.onViewStateSynced !== 'function') return;
  try {
    pyBridge.onViewStateSynced(
      JSON.stringify({
        explode: viewState.explode,
        wireframe: viewState.wireframe,
        labels: viewState.labels,
        edges: viewState.edges,
        ortho: viewState.ortho,
        blueprint: viewState.blueprint,
        camera: viewState.camera,
        paused: viewState.paused,
        partCount: trackedParts.length,
        isPlaceholder: isPlaceholder
      })
    );
  } catch (err) {
    console.error('[viewer3d] Failed to emit view state.', err);
  }
}

controls.addEventListener('start', () => {
  if (isLoading) {
    userOrbitedDuringLoad = true;
  }
});

function normalizeKey(raw) {
  return String(raw || '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
}

function humanizeName(raw) {
  const cleaned = String(raw || '')
    .replace(/[_.-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return '';
  return cleaned
    .split(' ')
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : ''))
    .join(' ');
}

function clearLabels() {
  for (const el of labelNodes) {
    if (el && el.parentNode) {
      el.parentNode.removeChild(el);
    }
  }
  labelNodes.length = 0;
}

function disposeActiveModel() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }

  clearLabels();
  trackedParts = [];
  activeManifest = null;
  isPlaceholder = false;

  if (activeModelGroup) {
    scene.remove(activeModelGroup);

    const geometries = new Set();
    const materials = new Set();
    const textures = new Set();

    activeModelGroup.traverse((obj) => {
      if (obj.geometry && obj.geometry.isBufferGeometry) {
        geometries.add(obj.geometry);
      }
      const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
      for (const mat of mats) {
        if (!mat) continue;
        materials.add(mat);
        for (const val of Object.values(mat)) {
          if (val && typeof val === 'object' && val.isTexture === true) {
            textures.add(val);
          }
        }
      }
    });

    for (const geo of geometries) geo.dispose();
    for (const tex of textures) tex.dispose();
    for (const mat of materials) mat.dispose();
    activeModelGroup = null;
  }

  startLoop();
}

function registerPart(id, label, object, explodeVec) {
  const el = document.createElement('div');
  el.className = 'part-label';
  el.textContent = label;
  labelsLayer.appendChild(el);
  labelNodes.push(el);

  trackedParts.push({
    id,
    label,
    object,
    basePos: object.position.clone(),
    explodeVec: explodeVec.clone(),
    labelEl: el
  });
}

function computeAutoExplodeVector(object, assemblyCenter, radius) {
  const meshBox = new THREE.Box3().setFromObject(object);
  const meshCenter = new THREE.Vector3();
  meshBox.getCenter(meshCenter);

  const deltaVec = meshCenter.sub(assemblyCenter);
  const dist = deltaVec.length();
  const anchorThreshold = 0.025 * radius;
  const maxOffset = 0.45 * radius;

  if (dist < anchorThreshold) {
    return new THREE.Vector3(0, 0, 0);
  }
  const dir = deltaVec.normalize();
  const mag = Math.min(Math.max(dist * 0.65, 0.15 * radius), maxOffset);
  return dir.multiplyScalar(mag);
}

function buildTrackedParts(rootObj, manifest) {
  clearLabels();
  trackedParts = [];

  const assemblyBox = new THREE.Box3().setFromObject(rootObj);
  const assemblyCenter = new THREE.Vector3();
  const assemblySphere = new THREE.Sphere();
  assemblyBox.getCenter(assemblyCenter);
  assemblyBox.getBoundingSphere(assemblySphere);
  const radius = Math.max(assemblySphere.radius || 1.0, 0.001);

  const manifestMap = new Map();
  const normManifestMap = new Map();
  if (manifest && Array.isArray(manifest.parts)) {
    for (const item of manifest.parts) {
      if (item && item.id) {
        const rawId = String(item.id);
        manifestMap.set(rawId, item);
        const nk = normalizeKey(rawId);
        if (nk && !normManifestMap.has(nk)) {
          normManifestMap.set(nk, item);
        }
      }
    }
  }

  const seenLabels = new Map();
  const uniqueLabel = (baseLabel) => {
    const count = (seenLabels.get(baseLabel) || 0) + 1;
    seenLabels.set(baseLabel, count);
    return count === 1 ? baseLabel : `${baseLabel} (${count})`;
  };

  const candidates = [];
  rootObj.traverse((child) => {
    if (!child.isMesh) return;
    const raw = (child.name || '').trim();
    if (!raw || /^(scene|rootnode|root)$/i.test(raw)) return;
    if (isGhostNodeName(raw)) return;
    candidates.push(child);
  });

  if (manifestMap.size > 0 || normManifestMap.size > 0) {
    const matchedObjects = new Set();
    rootObj.traverse((obj) => {
      if (!obj.isMesh && !obj.isGroup) return;
      const rawName = (obj.name || '').trim();
      if (!rawName) return;
      const meta = manifestMap.get(rawName) || normManifestMap.get(normalizeKey(rawName));
      if (!meta) return;

      // Avoid double-registering a child mesh when its parent group already matched
      let ancestorMatched = false;
      let cur = obj.parent;
      while (cur) {
        if (matchedObjects.has(cur)) {
          ancestorMatched = true;
          break;
        }
        cur = cur.parent;
      }
      if (ancestorMatched) return;

      matchedObjects.add(obj);
      let expVec;
      if (Array.isArray(meta.explode) && meta.explode.length === 3) {
        expVec = new THREE.Vector3(
          Number(meta.explode[0]) || 0,
          Number(meta.explode[1]) || 0,
          Number(meta.explode[2]) || 0
        );
      } else {
        expVec = computeAutoExplodeVector(obj, assemblyCenter, radius);
      }
      const lbl = uniqueLabel(meta.label || humanizeName(rawName) || rawName);
      registerPart(rawName, lbl, obj, expVec);
    });
  }

  if (trackedParts.length === 0 && candidates.length > 1) {
    for (const mesh of candidates) {
      const expVec = computeAutoExplodeVector(mesh, assemblyCenter, radius);
      const lbl = uniqueLabel(humanizeName(mesh.name));
      registerPart(mesh.name, lbl, mesh, expVec);
    }
  }
}

function updateExplode() {
  for (const p of trackedParts) {
    p.object.position.copy(p.basePos).addScaledVector(p.explodeVec, viewState.explode);
  }
}

function ensureEdges(mesh) {
  for (const child of mesh.children) {
    if (child.isLineSegments && child.name === '__jarvis_edges') {
      return;
    }
  }
  try {
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(mesh.geometry, 28),
      new THREE.LineBasicMaterial({ color: 0x0b1220 })
    );
    edges.name = '__jarvis_edges';
    mesh.add(edges);
  } catch (err) {
    console.error('[viewer3d] Failed to build edge lines.', err);
  }
}

function isGhostNodeName(name) {
  return /^ghost_/i.test(String(name || '').trim());
}

function collectGhostNames(manifest) {
  const names = new Set();
  if (manifest && Array.isArray(manifest.failed_parts)) {
    for (const item of manifest.failed_parts) {
      if (!item) continue;
      const ghostName = String(item.ghost_node_name || '').trim();
      const partId = String(item.id || '').trim();
      if (ghostName) names.add(ghostName.toLowerCase());
      if (partId) names.add(`ghost_${partId}`.toLowerCase());
    }
  }
  return names;
}

function isGhostMesh(obj) {
  if (!obj || !obj.isMesh) return false;
  if (obj.userData && obj.userData.isGhost) return true;
  return isGhostNodeName(obj.name);
}

function applyGhostStyling(rootObj, manifest) {
  const ghostNames = collectGhostNames(manifest);
  rootObj.traverse((obj) => {
    if (!obj.isMesh) return;
    const rawName = String(obj.name || '').trim();
    if (!isGhostNodeName(rawName) && !ghostNames.has(rawName.toLowerCase())) return;
    const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
    for (const mat of mats) {
      if (mat) mat.dispose();
    }
    obj.material = new THREE.MeshBasicMaterial({
      color: 0xff4d4d,
      wireframe: true,
      transparent: true,
      opacity: 0.3,
      depthWrite: false
    });
    obj.userData.isGhost = true;
  });
}

function applyRenderMode() {
  const bp = Boolean(viewState.blueprint);
  scene.background = new THREE.Color(bp ? BLUEPRINT_BG : DEFAULT_BG);
  gridHelper.visible = bp;
  if (!activeModelGroup) return;
  const edgeHex = bp ? 0xffffff : 0x0b1220;
  const edgesWanted = Boolean(viewState.edges || bp);
  activeModelGroup.traverse((obj) => {
    if (obj.isMesh && obj.material && !isGhostMesh(obj)) {
      if (bp) {
        ensureEdges(obj);
      }
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        if (!mat) continue;
        if ('wireframe' in mat) {
          mat.wireframe = Boolean(viewState.wireframe);
        }
        mat.visible = !bp;
      }
    }
    if (obj.isLineSegments && obj.name === '__jarvis_edges') {
      obj.visible = edgesWanted;
      if (obj.material && obj.material.color) {
        obj.material.color.setHex(edgeHex);
      }
    }
  });
}

function syncOrthoFrustum() {
  const { width: w, height: h } = getViewportSize();
  const aspect = Math.max(0.01, w / h);
  let radius = 2.0;
  if (activeModelGroup) {
    const box = new THREE.Box3().setFromObject(activeModelGroup);
    const sphere = new THREE.Sphere();
    box.getBoundingSphere(sphere);
    radius = Math.max(sphere.radius || 1.5, 0.5);
  }
  const halfH = radius * 1.4;
  orthoCamera.left = -halfH * aspect;
  orthoCamera.right = halfH * aspect;
  orthoCamera.top = halfH;
  orthoCamera.bottom = -halfH;
  orthoCamera.updateProjectionMatrix();
}

function applyCameraMode() {
  const wantOrtho = Boolean(viewState.ortho);
  const nextCam = wantOrtho ? orthoCamera : camera;
  if (nextCam !== activeCamera) {
    nextCam.position.copy(activeCamera.position);
    nextCam.quaternion.copy(activeCamera.quaternion);
    activeCamera = nextCam;
    controls.object = activeCamera;
    controls.update();
  }
  if (wantOrtho) {
    syncOrthoFrustum();
  }
}

function applyCameraPreset(preset) {
  if (!preset) return;
  viewState.camera = preset;
  const target = new THREE.Vector3(0, 0, 0);
  const sphere = new THREE.Sphere();
  if (activeModelGroup) {
    const box = new THREE.Box3().setFromObject(activeModelGroup);
    box.getCenter(target);
    box.getBoundingSphere(sphere);
  }
  const distScale = Math.max((sphere.radius || 1.5) / 1.8, 0.75);

  if (preset === 'side') {
    activeCamera.position.set(target.x, target.y + 0.4 * distScale, target.z + 6.5 * distScale);
  } else if (preset === 'front') {
    activeCamera.position.set(target.x + 6.5 * distScale, target.y + 0.4 * distScale, target.z);
  } else if (preset === 'top') {
    activeCamera.position.set(target.x, target.y + 6.5 * distScale, target.z + 0.01);
  } else {
    activeCamera.position.set(target.x + 4.5 * distScale, target.y + 3.0 * distScale, target.z + 5.5 * distScale);
  }

  applyCameraMode();
  controls.target.copy(target);
  controls.update();
}

function focusPartByName(queryText) {
  const q = normalizeKey(queryText).replace(/_/g, ' ');
  if (!q) return;
  const match = trackedParts.find((p) =>
    normalizeKey(p.label).replace(/_/g, ' ').includes(q) ||
    normalizeKey(p.id).replace(/_/g, ' ').includes(q)
  );
  if (!match) return;
  const box = new THREE.Box3().setFromObject(match.object);
  const center = new THREE.Vector3();
  box.getCenter(center);
  controls.target.copy(center);
  controls.update();
}

function updateLabels() {
  const w = rootEl.clientWidth;
  const h = rootEl.clientHeight;
  for (const p of trackedParts) {
    if (!viewState.labels || !p.object.visible) {
      p.labelEl.style.display = 'none';
      continue;
    }
    const box = new THREE.Box3().setFromObject(p.object);
    const pos = new THREE.Vector3();
    box.getCenter(pos);
    pos.y = box.max.y + 0.15;
    pos.project(activeCamera);

    if (pos.z > 1) {
      p.labelEl.style.display = 'none';
      continue;
    }
    p.labelEl.style.display = 'block';
    p.labelEl.style.left = `${(pos.x * 0.5 + 0.5) * w}px`;
    p.labelEl.style.top = `${(-pos.y * 0.5 + 0.5) * h}px`;
  }
}

function applyDeltaImmediate(delta, isInitialLoad = false) {
  if (!delta || typeof delta !== 'object') return;

  if (typeof delta.explode === 'number') {
    viewState.explode = Math.max(0.0, Math.min(1.0, delta.explode));
    updateExplode();
  }
  if (typeof delta.wireframe === 'boolean') {
    viewState.wireframe = delta.wireframe;
    applyRenderMode();
  }
  if (typeof delta.edges === 'boolean') {
    viewState.edges = delta.edges;
    applyRenderMode();
  }
  if (typeof delta.blueprint === 'boolean') {
    viewState.blueprint = delta.blueprint;
    applyRenderMode();
  }
  if (typeof delta.ortho === 'boolean') {
    viewState.ortho = delta.ortho;
    applyCameraMode();
  }
  if (typeof delta.labels === 'boolean') {
    viewState.labels = delta.labels;
    updateLabels();
  }
  if (typeof delta.paused === 'boolean') {
    viewState.paused = delta.paused;
  }
  if (typeof delta.camera === 'string') {
    if (!isInitialLoad || !userOrbitedDuringLoad) {
      applyCameraPreset(delta.camera);
    }
  }
  if (typeof delta.focus_part === 'string') {
    focusPartByName(delta.focus_part);
  }
  emitViewStateChanged();
  if (delta.snapshot === true) {
    captureSnapshot();
  }
}

function finalizeLoadedGroup(group, manifestObj, placeholderFlag, overrides = {}) {
  disposeActiveModel();
  activeModelGroup = group;
  activeManifest = manifestObj || null;
  isPlaceholder = Boolean(placeholderFlag);
  scene.add(activeModelGroup);

  Object.assign(
    viewState,
    { explode: 0.0, wireframe: false, labels: true, edges: false, ortho: false, blueprint: false, camera: 'iso', paused: false },
    overrides || {}
  );

  buildTrackedParts(activeModelGroup, activeManifest);
  applyGhostStyling(activeModelGroup, activeManifest);
  if (isPlaceholder) {
    const el = document.createElement('div');
    el.className = 'part-label';
    el.textContent = 'Placeholder Cube';
    labelsLayer.appendChild(el);
    labelNodes.push(el);
    trackedParts.push({
      id: 'placeholder_cube',
      label: 'Placeholder Cube',
      object: activeModelGroup,
      basePos: activeModelGroup.position.clone(),
      explodeVec: new THREE.Vector3(0, 0, 0),
      labelEl: el
    });
  }

  updateExplode();
  applyRenderMode();
  applyCameraPreset(viewState.camera);
  updateLabels();

  isLoading = false;
  if (Object.keys(pendingActions).length > 0) {
    const queued = pendingActions;
    pendingActions = {};
    applyDeltaImmediate(queued, true);
  } else {
    emitViewStateChanged();
  }

  if (!placeholderFlag) {
    hideErrorOverlay();
  }
}

function spawnPlaceholderCube() {
  const grp = new THREE.Group();
  grp.name = 'PlaceholderCubeGroup';
  const mat = new THREE.MeshStandardMaterial({ color: 0x38e8ff, metalness: 0.4, roughness: 0.4 });
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.4, 1.4), mat);
  mesh.name = 'Placeholder Cube';
  grp.add(mesh);
  finalizeLoadedGroup(grp, null, true);
}

function attachManifestAndFinalize(rootObj, manifestUrl, modelUrl, overrides) {
  const finish = (manifestData) => {
    try {
      finalizeLoadedGroup(rootObj, manifestData, false, overrides);
      hideErrorOverlay();
    } catch (finalizeErr) {
      isLoading = false;
      emitViewportError(
        'finalize',
        finalizeErr && finalizeErr.message ? finalizeErr.message : String(finalizeErr),
        modelUrl
      );
    }
  };

  if (!manifestUrl) {
    finish(null);
    return;
  }

  fetch(manifestUrl)
    .then((r) => {
      if (!r.ok) {
        emitViewportError('manifest', `HTTP ${r.status} ${r.statusText}`, manifestUrl);
        return null;
      }
      return r.json();
    })
    .then((mJson) => finish(mJson))
    .catch((fetchErr) => {
      emitViewportError(
        'manifest',
        fetchErr && fetchErr.message ? fetchErr.message : String(fetchErr),
        manifestUrl
      );
      finish(null);
    });
}

function isStlUrl(url) {
  const clean = String(url || '').split('?')[0].split('#')[0].toLowerCase();
  return clean.endsWith('.stl');
}

function loadModel(modelUrl, manifestUrl = null, overrides = {}) {
  hideErrorOverlay();
  if (!modelUrl) {
    emitViewportError('loadModel', 'No modelUrl provided; spawning placeholder cube.');
    spawnPlaceholderCube();
    return;
  }

  isLoading = true;
  userOrbitedDuringLoad = false;

  if (isStlUrl(modelUrl)) {
    if (!stlLoader || typeof stlLoader.load !== 'function') {
      isLoading = false;
      emitViewportError('loadModel', 'STLLoader is not initialized.', modelUrl);
      return;
    }
    try {
      stlLoader.load(
        modelUrl,
        (geometry) => {
          geometry.computeVertexNormals();
          const mat = new THREE.MeshStandardMaterial({
            color: 0x7dd3fc,
            metalness: 0.25,
            roughness: 0.55
          });
          const mesh = new THREE.Mesh(geometry, mat);
          mesh.name = 'stl_mesh';
          const group = new THREE.Group();
          group.name = 'StlModelGroup';
          group.add(mesh);
          attachManifestAndFinalize(group, manifestUrl, modelUrl, overrides);
        },
        undefined,
        (loadErr) => {
          isLoading = false;
          const reason =
            (loadErr && (loadErr.message || (loadErr.target && loadErr.target.statusText))) ||
            String(loadErr || 'Unknown STL load error');
          emitViewportError('stlLoader.load', reason, modelUrl);
        }
      );
    } catch (syncErr) {
      isLoading = false;
      emitViewportError(
        'stlLoader.invoke',
        syncErr && syncErr.message ? syncErr.message : String(syncErr),
        modelUrl
      );
    }
    return;
  }

  if (!gltfLoader || typeof gltfLoader.load !== 'function') {
    isLoading = false;
    emitViewportError('loadModel', 'GLTFLoader is not initialized.', modelUrl);
    return;
  }

  try {
    gltfLoader.load(
      modelUrl,
      (gltf) => {
        const root = gltf && gltf.scene ? gltf.scene : new THREE.Group();
        attachManifestAndFinalize(root, manifestUrl, modelUrl, overrides);
      },
      undefined,
      (loadErr) => {
        isLoading = false;
        const reason =
          (loadErr && (loadErr.message || (loadErr.target && loadErr.target.statusText))) ||
          String(loadErr || 'Unknown GLTF/network load error');
        emitViewportError('gltfLoader.load', reason, modelUrl);
      }
    );
  } catch (syncErr) {
    isLoading = false;
    emitViewportError(
      'gltfLoader.invoke',
      syncErr && syncErr.message ? syncErr.message : String(syncErr),
      modelUrl
    );
  }
}

function applyDelta(delta) {
  if (!delta || typeof delta !== 'object') return;

  if (!activeModelGroup && !isLoading) {
    Object.assign(pendingActions, delta);
    spawnPlaceholderCube();
    return;
  }

  if (isLoading) {
    Object.assign(pendingActions, delta);
    return;
  }

  applyDeltaImmediate(delta, false);
}

function captureSnapshot() {
  updateLabels();
  renderer.render(scene, activeCamera);
  const dataUrl = renderer.domElement.toDataURL('image/png');
  const meta = JSON.stringify({
    state: viewState,
    placeholder: isPlaceholder,
    partCount: trackedParts.length
  });
  if (pyBridge && typeof pyBridge.onSnapshotCaptured === 'function') {
    pyBridge.onSnapshotCaptured(dataUrl, meta);
  }
}

window.jarvisViewport = {
  loadModel,
  applyDelta,
  disposeActiveModel,
  captureSnapshot,
  showError: showErrorOverlay
};

window.addEventListener('resize', () => {
  const { width: w, height: h } = getViewportSize();
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  syncOrthoFrustum();
  renderer.setSize(w, h);
});

function startLoop() {
  if (rafId !== null) return;
  const tick = () => {
    rafId = requestAnimationFrame(tick);
    if (!viewState.paused && activeModelGroup) {
      activeModelGroup.rotation.y += 0.008;
    }
    controls.update();
    updateLabels();
    renderer.render(scene, activeCamera);
  };
  rafId = requestAnimationFrame(tick);
}

startLoop();
