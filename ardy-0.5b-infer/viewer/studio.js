import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

const stage = document.querySelector('#stage');
const stageStatus = document.querySelector('#stage-status');
const clipInfo = document.querySelector('#clip-info');
const avatarStatus = document.querySelector('#avatar-status');
const avatarName = document.querySelector('#avatar-name');
const generationStatus = document.querySelector('#generation-status');
const timeline = document.querySelector('#timeline');
const timeLabel = document.querySelector('#time');
const play = document.querySelector('#play');
const restart = document.querySelector('#restart');
const loop = document.querySelector('#loop');
const cameraButton = document.querySelector('#camera');
const upload = document.querySelector('#upload');
const avatarFile = document.querySelector('#avatar-file');
const defaultAvatar = document.querySelector('#default-avatar');
const form = document.querySelector('#generate-form');
const generate = document.querySelector('#generate');

const somaToHuman = {
  Hips: 'hips', Spine1: 'spine', Spine2: 'chest', Chest: 'upperChest',
  Neck2: 'neck', Head: 'head', LeftEye: 'leftEye', RightEye: 'rightEye', Jaw: 'jaw',
};
for (const side of ['Left', 'Right']) {
  const hand = side.toLowerCase();
  for (const [source, target] of Object.entries({
    Shoulder: 'Shoulder', Arm: 'UpperArm', ForeArm: 'LowerArm', Hand: 'Hand',
    Leg: 'UpperLeg', Shin: 'LowerLeg', Foot: 'Foot', ToeBase: 'Toes',
  })) {
    somaToHuman[side + source] = hand + target;
  }
  for (const finger of ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']) {
    const segments = finger === 'Thumb' ? ['Metacarpal', 'Proximal', 'Distal'] : ['Proximal', 'Intermediate', 'Distal'];
    const target = finger === 'Pinky' ? 'Little' : finger;
    segments.forEach((segment, index) => {
      const joint = index + (finger === 'Thumb' ? 1 : 2);
      somaToHuman[side + 'Hand' + finger + joint] = hand + target + segment;
    });
  }
}

const somaHipHeight = 0.99; // SOMA77 neutral pelvis height above the toes, in metres.
const rig = fetch('./assets/soma77_parents.json').then(readJson);

function bindRig(vrm, names) {
  const indices = new Map();
  names.forEach((name, index) => {
    const human = somaToHuman[name];
    const node = human && vrm.humanoid.getNormalizedBoneNode(human);
    if (node) indices.set(node, index);
  });
  // Use the actual normalized VRM hierarchy, which can omit chest, shoulders, or fingers.
  return Array.from(indices, ([node, index]) => ({ node, index, parent: indices.get(node.parent) }));
}

async function readJson(response) {
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function status(element, message, error = false) {
  element.textContent = message;
  element.dataset.error = String(error);
}

function createStage() {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#252e31');
  scene.fog = new THREE.FogExp2('#252e31', 0.14);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.domElement.setAttribute('aria-label', 'VRM 三维动作舞台');
  stage.prepend(renderer.domElement);

  const camera = new THREE.PerspectiveCamera(34, 1, 0.01, 80);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.maxPolarAngle = Math.PI * 0.49;
  const grid = new THREE.GridHelper(60, 120, '#637272', '#455253');
  grid.position.y = -0.006;
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.MeshBasicMaterial({ color: '#303a3c' }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.012;
  const key = new THREE.DirectionalLight('#fff1e3', 2.25);
  key.position.set(1.5, 3, 4);
  scene.add(grid, floor, new THREE.HemisphereLight('#ebf7ff', '#626461', 1.65), key);

  const manager = new THREE.LoadingManager();
  manager.setURLModifier((url) => {
    if (url.startsWith('blob:') || url.startsWith('data:')) return url;
    throw new Error('请使用内嵌贴图和资源的 VRM 文件');
  });
  const loader = new GLTFLoader(manager).register((parser) => new VRMLoaderPlugin(parser));

  let avatar, clip, avatarRequest = 0;
  let elapsed = 0;
  let playing = false;
  let lastFrame = null;
  const focus = new THREE.Vector3();
  const movement = new THREE.Vector3();
  const sampled = new THREE.Quaternion();
  const next = new THREE.Quaternion();
  const parent = new THREE.Quaternion();

  function resetCamera() {
    const height = avatar?.scale * somaHipHeight || 0.9;
    orbit.minDistance = height * 1.2;
    orbit.maxDistance = height * 12;
    focus.set(0, height, 0);
    if (avatar) {
      const { position } = avatar.hips;
      focus.x = (position.x - avatar.rest.x) * avatar.direction;
      focus.z = (position.z - avatar.rest.z) * avatar.direction;
    }
    orbit.target.copy(focus);
    const wide = Math.max(1, 0.9 / camera.aspect);
    camera.position.copy(focus).add(new THREE.Vector3(1.35, 0.38, 3.8).multiplyScalar(height * wide));
    orbit.update();
  }
  const observer = new ResizeObserver(() => {
    const { clientWidth, clientHeight } = stage;
    if (!clientWidth || !clientHeight) return;
    camera.aspect = clientWidth / clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(clientWidth, clientHeight, false);
    if (!avatar) resetCamera();
  });
  observer.observe(stage);
  resetCamera();

  function sample(index, frame, following, blend, out) {
    const stride = 77 * 4;
    const offset = index * 4;
    return out.fromArray(clip.rotations, frame * stride + offset).normalize()
      .slerp(next.fromArray(clip.rotations, following * stride + offset).normalize(), blend);
  }

  function applyPose() {
    if (!avatar || !clip) return;
    const position = Math.min(clip.frames - 1, elapsed * clip.fps);
    const frame = Math.floor(position);
    const following = Math.min(frame + 1, clip.frames - 1);
    const blend = position - frame;
    const { hips, rest, scale, direction, bindings } = avatar;
    for (const binding of bindings) {
      sample(binding.index, frame, following, blend, sampled);
      if (binding.parent !== undefined) {
        sampled.premultiply(sample(binding.parent, frame, following, blend, parent).invert());
      }
      binding.node.quaternion.set(direction * sampled.x, sampled.y, direction * sampled.z, sampled.w);
    }
    const root = (axis) => THREE.MathUtils.lerp(clip.hips[3 * frame + axis], clip.hips[3 * following + axis], blend);
    const x = (root(0) - clip.hips[0]) * scale;
    const z = (root(2) - clip.hips[2]) * scale;
    hips.position.set(rest.x + direction * x, rest.y + (root(1) - somaHipHeight) * scale, rest.z + direction * z);
    movement.set(x - focus.x, 0, z - focus.z);
    orbit.target.add(movement);
    camera.position.add(movement);
    focus.x = x;
    focus.z = z;
  }

  function updateTransport() {
    const duration = clip?.duration ?? 0;
    timeline.value = elapsed;
    timeLabel.textContent = `${elapsed.toFixed(2)} / ${duration.toFixed(2)} 秒`;
    play.textContent = playing ? '暂停' : '播放';
    play.disabled = restart.disabled = timeline.disabled = !avatar || !clip;
  }

  function setClip(data) {
    if (!Number.isInteger(data.frames) || data.frames < 1 || !(data.fps > 0) ||
        data.rotations?.length !== data.frames * 77 * 4 || data.hips?.length !== data.frames * 3) {
      throw new Error('收到的动作数据格式不正确');
    }
    clip = { ...data, duration: data.frames / data.fps };
    elapsed = 0;
    playing = true;
    timeline.max = clip.duration;
    clipInfo.textContent = `${data.frames} 帧 · ${data.fps} FPS`;
    clipInfo.title = data.text;
    applyPose();
    updateTransport();
  }

  async function loadAvatar(read, name) {
    const request = ++avatarRequest;
    status(avatarStatus, '正在加载角色…');
    defaultAvatar.disabled = true;
    try {
      const [{ names }, data] = await Promise.all([rig, read()]);
      const gltf = await loader.parseAsync(data, '');
      const vrm = gltf.userData.vrm;
      if (!vrm) {
        VRMUtils.deepDispose(gltf.scene);
        throw new Error('文件缺少 VRM 人体骨骼');
      }
      if (request !== avatarRequest) {
        VRMUtils.deepDispose(vrm.scene);
        return;
      }
      VRMUtils.rotateVRM0(vrm);
      const hips = vrm.humanoid.getNormalizedBoneNode('hips');
      if (!hips || hips.position.y <= 0) {
        VRMUtils.deepDispose(vrm.scene);
        throw new Error('角色需要有效的髋部骨骼高度');
      }
      // Animated meshes can move outside their original bounding volumes.
      vrm.scene.traverse((object) => { if (object.isSkinnedMesh) object.frustumCulled = false; });
      if (avatar) {
        scene.remove(avatar.vrm.scene);
        VRMUtils.deepDispose(avatar.vrm.scene);
      }
      avatar = {
        vrm, hips, rest: hips.position.clone(),
        scale: hips.position.y / somaHipHeight,
        direction: vrm.meta.metaVersion === '0' ? -1 : 1,
        bindings: bindRig(vrm, names),
      };
      scene.add(vrm.scene);
      resetCamera();
      applyPose();
      updateTransport();
      cameraButton.disabled = false;
      avatarName.textContent = name;
      stageStatus.hidden = true;
      status(avatarStatus, '支持 VRM 0.x 和 1.0，文件仅在浏览器中加载。');
    } catch (error) {
      if (request === avatarRequest) {
        status(avatarStatus, `加载失败 · ${error.message}`, true);
        if (!avatar) stageStatus.textContent = '角色加载失败，可选择其他 VRM 文件。';
      }
    } finally {
      if (request === avatarRequest) defaultAvatar.disabled = false;
    }
  }

  function step(now) {
    const dt = lastFrame === null ? 0 : (now - lastFrame) / 1000;
    lastFrame = now;
    if (avatar && clip && playing) {
      elapsed += dt;
      if (elapsed >= clip.duration) {
        if (loop.checked) {
          elapsed %= clip.duration;
          avatar.vrm.springBoneManager?.reset();
        } else {
          elapsed = clip.duration;
          playing = false;
        }
      }
      applyPose();
      updateTransport();
    }
    avatar?.vrm.update(Math.min(dt, 0.1));
    orbit.update();
    renderer.render(scene, camera);
  }
  renderer.setAnimationLoop(step);

  play.addEventListener('click', () => {
    if (!playing && elapsed >= clip.duration) elapsed = 0;
    playing = !playing;
    applyPose();
    updateTransport();
  });
  restart.addEventListener('click', () => {
    elapsed = 0;
    avatar.vrm.springBoneManager?.reset();
    applyPose();
    updateTransport();
  });
  timeline.addEventListener('input', () => {
    elapsed = Number(timeline.value);
    applyPose();
    avatar.vrm.springBoneManager?.reset();
    updateTransport();
  });
  cameraButton.addEventListener('click', resetCamera);
  return { loadAvatar, setClip, hasClip: () => Boolean(clip) };
}

function start() {
  const studio = createStage();
  const loadDefault = () => studio.loadAvatar(async () => {
    const response = await fetch('./sample.vrm');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.arrayBuffer();
  }, '默认角色 · Pixiv 样例');

  upload.disabled = false;
  upload.addEventListener('click', () => avatarFile.click());
  avatarFile.addEventListener('change', () => {
    const file = avatarFile.files[0];
    avatarFile.value = '';
    if (file) studio.loadAvatar(() => file.arrayBuffer(), file.name);
  });
  defaultAvatar.addEventListener('click', loadDefault);
  loadDefault();
  fetch('./demo-motion.json').then(readJson).then((data) => {
    if (!studio.hasClip()) studio.setClip(data);
  }).catch(() => {
    if (!studio.hasClip()) clipInfo.textContent = '示例未加载';
  });

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const { text, duration, steps, seed } = Object.fromEntries(new FormData(form));
    generate.disabled = true;
    status(generationStatus, '正在生成动作，首次生成需要加载模型…');
    try {
      const response = await fetch('./generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: text.trim(), duration: Number(duration), steps: Number(steps), seed: Number(seed) }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
      studio.setClip(data);
      const { timings } = JSON.parse(response.headers.get('X-ARDY-Metadata') || '{}');
      status(generationStatus, timings
        ? `动作已生成 · 编码 ${timings.encode_s.toFixed(2)} 秒 · 推理 ${timings.generate_s.toFixed(2)} 秒`
        : '动作已生成');
    } catch (error) {
      status(generationStatus, `生成失败 · ${error.message}`, true);
    } finally {
      generate.disabled = false;
    }
  });
}

try {
  start();
} catch (error) {
  stageStatus.textContent = '无法启动三维预览，请检查浏览器的 WebGL 支持。';
  generate.disabled = true;
  console.error(error);
}
