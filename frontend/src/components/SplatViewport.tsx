import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { DropInViewer, SceneFormat, SceneRevealMode } from '@mkkellogg/gaussian-splats-3d';
import {
  Aperture,
  Camera,
  Eye,
  EyeOff,
  Loader2,
  RotateCw,
  Target,
  Upload,
} from 'lucide-react';
import type { CamerasVizPayload, CameraVizItem, ViewportBg } from '../types';

interface SplatViewportProps {
  modelUrl: string | null;
  modelFormat?: 'ply' | 'splat';
  camerasPayload: CamerasVizPayload | null;
  bboxMin?: [number, number, number];
  bboxMax?: [number, number, number];
  selectedCameraId: number | null;
  onSelectCamera: (cam: CameraVizItem | null) => void;
  onDropLocalModel: (file: File) => void;
  onDropMediaFiles?: (files: File[]) => void;
  hasActiveProject?: boolean;
  statusBadge?: string | null;
  bg: ViewportBg;
  onChangeBg: (bg: ViewportBg) => void;
}

const BG_MAP: Record<ViewportBg, { hex: string; grid1: number; grid2: number; label: string }> = {
  black: { hex: '#09090b', grid1: 0x27272a, grid2: 0x18181b, label: '纯黑' },
  white: { hex: '#f8fafc', grid1: 0xcbd5e1, grid2: 0xe2e8f0, label: '纯白' },
  studio: { hex: '#d4d4d8', grid1: 0xa1a1aa, grid2: 0xb4b4bc, label: '浅灰棚' },
};

export const SplatViewport: React.FC<SplatViewportProps> = ({
  modelUrl,
  modelFormat,
  camerasPayload,
  bboxMin,
  bboxMax,
  selectedCameraId,
  onSelectCamera,
  onDropLocalModel,
  onDropMediaFiles,
  hasActiveProject = false,
  statusBadge = null,
  bg,
  onChangeBg,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const worldRootRef = useRef<THREE.Group | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const dropInRef = useRef<DropInViewer | null>(null);
  const frustumGroupRef = useRef<THREE.Group | null>(null);
  const gridRef = useRef<THREE.GridHelper | null>(null);

  const worldAlignRef = useRef<{
    quat: THREE.Quaternion;
    offset: THREE.Vector3;
    gridY: number;
  }>({
    quat: new THREE.Quaternion(),
    offset: new THREE.Vector3(0, 0, 0),
    gridY: -1.15,
  });

  const flyTargetRef = useRef<{
    pos: THREE.Vector3;
    lookAt: THREE.Vector3;
    active: boolean;
  }>({
    pos: new THREE.Vector3(0, 0.4, 2.5),
    lookAt: new THREE.Vector3(0, 0, 0),
    active: false,
  });

  const [showCameras, setShowCameras] = useState(false);
  const [autoRotate, setAutoRotate] = useState(false);
  const [showOriginalOverlay, setShowOriginalOverlay] = useState(true);
  const [loadingPct, setLoadingPct] = useState<number | null>(null);
  const [dragHover, setDragHover] = useState(false);
  const dragCounterRef = useRef(0);

  // Initialize Three.js WebGLRenderer + OrbitControls + DropInViewer
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(BG_MAP[bg].hex);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(
      48,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.03,
      100
    );
    camera.up.set(0, 1, 0);
    camera.position.set(1.8, 0.7, 2.2);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.rotateSpeed = 0.85;
    controls.zoomSpeed = 1.0;
    controls.panSpeed = 0.85;
    controls.screenSpacePanning = true;
    controls.minPolarAngle = 0.04;
    controls.maxPolarAngle = Math.PI - 0.04;
    controls.minDistance = 0.35;
    controls.maxDistance = 12;
    controls.target.set(0, 0, 0);
    controlsRef.current = controls;

    const onControlsStart = () => {
      flyTargetRef.current.active = false;
      setAutoRotate(false);
    };
    controls.addEventListener('start', onControlsStart);

    const grid = new THREE.GridHelper(4, 16, BG_MAP[bg].grid1, BG_MAP[bg].grid2);
    grid.position.y = worldAlignRef.current.gridY;
    scene.add(grid);
    gridRef.current = grid;

    // Canonical upright root: aligns tilted/inverted COLMAP or VGGT coordinates to Three.js +Y up
    // so camera.up can remain (0, 1, 0) permanently and OrbitControls never lock or invert.
    const worldRoot = new THREE.Group();
    scene.add(worldRoot);
    worldRootRef.current = worldRoot;

    const frustumGroup = new THREE.Group();
    frustumGroup.visible = false;
    worldRoot.add(frustumGroup);
    frustumGroupRef.current = frustumGroup;

    const dropIn = new DropInViewer({
      sharedMemoryForWorkers: false,
      gpuAcceleratedSort: false,
      integerBasedSort: true,
      antialiased: true,
      splatAlphaRemovalThreshold: 5,
      sceneRevealMode: SceneRevealMode.Instant,
      dynamicScene: true,
    });
    worldRoot.add(dropIn);
    dropInRef.current = dropIn;

    // Click raycast on camera frustums
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downX = 0;
    let downY = 0;

    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };
    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
      if (!frustumGroup.visible) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(frustumGroup.children, true);
      if (hits.length > 0) {
        let obj: THREE.Object3D | null = hits[0].object;
        while (obj && obj.userData.camItem === undefined) {
          obj = obj.parent;
        }
        if (obj?.userData.camItem) {
          onSelectCamera(obj.userData.camItem as CameraVizItem);
        }
      }
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    const ro = new ResizeObserver(() => {
      if (!container) return;
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);

      if (flyTargetRef.current.active) {
        camera.position.lerp(flyTargetRef.current.pos, 0.16);
        controls.target.lerp(flyTargetRef.current.lookAt, 0.16);
        if (camera.position.distanceTo(flyTargetRef.current.pos) < 0.015) {
          flyTargetRef.current.active = false;
        }
      }

      controls.update();
      renderer.render(scene, camera);
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.removeEventListener('start', onControlsStart);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      controls.dispose();
      dropIn.dispose().catch(() => {});
      renderer.dispose();
      rendererRef.current = null;
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Update background & grid color cleanly
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    const cfg = BG_MAP[bg];
    scene.background = new THREE.Color(cfg.hex);

    if (gridRef.current) {
      scene.remove(gridRef.current);
      gridRef.current.geometry.dispose();
      gridRef.current = new THREE.GridHelper(4, 16, cfg.grid1, cfg.grid2);
      gridRef.current.position.y = worldAlignRef.current.gridY;
      scene.add(gridRef.current);
    }
  }, [bg]);

  // Toggle turntable auto-rotate
  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = autoRotate;
      controlsRef.current.autoRotateSpeed = 2.4;
    }
  }, [autoRotate]);

  // Load new .ply or .splat model into DropInViewer
  useEffect(() => {
    const dropIn = dropInRef.current;
    if (!dropIn || !modelUrl) return;

    let cancelled = false;
    const loadScene = async () => {
      setLoadingPct(0);
      try {
        while (dropIn.getSceneCount() > 0) {
          await dropIn.removeSplatScene(0, false);
        }
        if (cancelled) return;

        const isSplat =
          modelFormat === 'splat' ||
          modelUrl.toLowerCase().endsWith('.splat');

        await dropIn.addSplatScene(modelUrl, {
          format: isSplat ? SceneFormat.Splat : SceneFormat.Ply,
          showLoadingUI: false,
          splatAlphaRemovalThreshold: 5,
          onProgress: (percent: number) => {
            if (!cancelled) setLoadingPct(Math.round(percent));
          },
        });
      } catch (err) {
        console.error('Failed to load splat model:', err);
      } finally {
        if (!cancelled) setLoadingPct(null);
      }
    };

    loadScene();
    return () => {
      cancelled = true;
    };
  }, [modelFormat, modelUrl]);

  // Align worldRoot upright to +Y and rebuild 3D camera frustums when camerasPayload/bbox changes
  useEffect(() => {
    const group = frustumGroupRef.current;
    const worldRoot = worldRootRef.current;
    if (!group || !worldRoot) return;

    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
    }

    const center =
      bboxMin && bboxMax
        ? new THREE.Vector3(
            (bboxMin[0] + bboxMax[0]) * 0.5,
            (bboxMin[1] + bboxMax[1]) * 0.5,
            (bboxMin[2] + bboxMax[2]) * 0.5
          )
        : new THREE.Vector3(0, 0, 0);

    const Y_UP = new THREE.Vector3(0, 1, 0);
    const cam0 = camerasPayload?.cameras?.[0];
    const srcUp = new THREE.Vector3(...(cam0?.up || camerasPayload?.camera_up || [0, 1, 0]));
    if (srcUp.lengthSq() < 1e-6) {
      srcUp.set(0, 1, 0);
    } else {
      srcUp.normalize();
    }

    const qAlign = new THREE.Quaternion();
    if (srcUp.dot(Y_UP) < -0.9999) {
      qAlign.setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
    } else {
      qAlign.setFromUnitVectors(srcUp, Y_UP);
    }

    const offset = center.clone().applyQuaternion(qAlign).negate();
    const gridOffset =
      bboxMin && bboxMax
        ? Math.max(
            0.95,
            Math.hypot(bboxMax[0] - bboxMin[0], bboxMax[1] - bboxMin[1], bboxMax[2] - bboxMin[2]) * 0.48
          )
        : 1.15;
    const gridY = -gridOffset;

    worldAlignRef.current = {
      quat: qAlign.clone(),
      offset: offset.clone(),
      gridY,
    };

    worldRoot.quaternion.copy(qAlign);
    worldRoot.position.copy(offset);

    if (gridRef.current) {
      gridRef.current.quaternion.identity();
      gridRef.current.position.set(0, gridY, 0);
    }

    if (!camerasPayload || camerasPayload.cameras.length === 0) return;

    if (cameraRef.current && controlsRef.current && cam0) {
      const pos0World = new THREE.Vector3(...cam0.position).applyQuaternion(qAlign).add(offset);
      const dist = Math.max(2.2, Math.min(4.4, pos0World.length() * 0.85));
      const idealPos =
        pos0World.lengthSq() > 1e-6
          ? pos0World.clone().normalize().multiplyScalar(dist)
          : new THREE.Vector3(0, 0.6, 2.8);

      flyTargetRef.current.active = false;
      cameraRef.current.up.set(0, 1, 0);
      cameraRef.current.position.copy(idealPos);
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }

    camerasPayload.cameras.forEach((cam) => {
      const isSelected = cam.id === selectedCameraId;
      const color = isSelected ? 0x38bdf8 : 0xf59e0b;

      const pyramid = new THREE.Group();
      pyramid.userData.camItem = cam;

      const w = 0.085;
      const h = w / Math.max(0.5, cam.aspect);
      const d = 0.13;
      const verts = new Float32Array([
        0, 0, 0, -w, -h, d,
        0, 0, 0, w, -h, d,
        0, 0, 0, w, h, d,
        0, 0, 0, -w, h, d,
        -w, -h, d, w, -h, d,
        w, -h, d, w, h, d,
        w, h, d, -w, h, d,
        -w, h, d, -w, -h, d,
      ]);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
      const lines = new THREE.LineSegments(
        geo,
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: isSelected ? 1 : 0.72 })
      );
      pyramid.add(lines);

      // Clickable invisible proxy sphere for easy picking
      const hitSphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.11, 8, 8),
        new THREE.MeshBasicMaterial({ visible: false })
      );
      pyramid.add(hitSphere);

      const pos = new THREE.Vector3(...cam.position);
      const fwd = new THREE.Vector3(...cam.forward).normalize();
      const up = new THREE.Vector3(...cam.up).normalize();
      const right = new THREE.Vector3().crossVectors(up, fwd).normalize();
      const basis = new THREE.Matrix4().makeBasis(right, up, fwd);
      pyramid.position.copy(pos);
      pyramid.quaternion.setFromRotationMatrix(basis);

      group.add(pyramid);
    });
  }, [bboxMax, bboxMin, camerasPayload, selectedCameraId]);

  useEffect(() => {
    if (frustumGroupRef.current) {
      frustumGroupRef.current.visible = showCameras;
    }
  }, [showCameras]);

  // Smoothly fly 3D camera into selected input photo viewpoint (in aligned +Y world space)
  useEffect(() => {
    if (selectedCameraId === null || !camerasPayload) return;
    const cam = camerasPayload.cameras.find((c) => c.id === selectedCameraId);
    if (!cam) return;

    const { quat, offset } = worldAlignRef.current;
    const posWorld = new THREE.Vector3(...cam.position).applyQuaternion(quat).add(offset);

    setAutoRotate(false);
    flyTargetRef.current = {
      pos: posWorld,
      lookAt: new THREE.Vector3(0, 0, 0),
      active: true,
    };
  }, [camerasPayload, selectedCameraId]);

  const handleResetView = () => {
    onSelectCamera(null);
    const { quat, offset } = worldAlignRef.current;
    const cam0 = camerasPayload?.cameras?.[0];
    let targetPos = new THREE.Vector3(1.8, 0.7, 2.2);
    if (cam0) {
      const pos0World = new THREE.Vector3(...cam0.position).applyQuaternion(quat).add(offset);
      const dist = Math.max(2.2, Math.min(4.4, pos0World.length() * 0.85));
      if (pos0World.lengthSq() > 1e-6) {
        targetPos = pos0World.normalize().multiplyScalar(dist);
      }
    }

    flyTargetRef.current = {
      pos: targetPos,
      lookAt: new THREE.Vector3(0, 0, 0),
      active: true,
    };
  };

  const handleQuickView = (dir: 'front' | 'back' | 'left' | 'right' | 'top' | 'bottom') => {
    onSelectCamera(null);
    setAutoRotate(false);
    const curLen = cameraRef.current ? cameraRef.current.position.length() : 2.8;
    const d = Math.max(2.1, Math.min(4.6, curLen || 2.8));
    const vecMap: Record<typeof dir, THREE.Vector3> = {
      front: new THREE.Vector3(0, 0.25, d),
      back: new THREE.Vector3(0, 0.25, -d),
      left: new THREE.Vector3(-d, 0.25, 0),
      right: new THREE.Vector3(d, 0.25, 0),
      top: new THREE.Vector3(0, d, 0.18),
      bottom: new THREE.Vector3(0, -d, 0.18),
    };
    flyTargetRef.current = {
      pos: vecMap[dir],
      lookAt: new THREE.Vector3(0, 0, 0),
      active: true,
    };
  };

  const handleCaptureSnapshot = () => {
    const renderer = rendererRef.current;
    const scene = sceneRef.current;
    const camera = cameraRef.current;
    if (!renderer || !scene || !camera) return;
    renderer.render(scene, camera);
    const url = renderer.domElement.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    a.download = `SplatStudio_preview_${Date.now()}.png`;
    a.click();
  };

  const selectedCam =
    selectedCameraId !== null
      ? camerasPayload?.cameras.find((c) => c.id === selectedCameraId) ?? null
      : null;

  return (
    <div
      ref={mountRef}
      onDragEnter={(e) => {
        e.preventDefault();
        dragCounterRef.current += 1;
        setDragHover(true);
      }}
      onDragOver={(e) => {
        e.preventDefault();
        if (!dragHover) setDragHover(true);
      }}
      onDragLeave={(e) => {
        e.preventDefault();
        dragCounterRef.current = Math.max(0, dragCounterRef.current - 1);
        if (dragCounterRef.current === 0 || !e.currentTarget.contains(e.relatedTarget as Node)) {
          dragCounterRef.current = 0;
          setDragHover(false);
        }
      }}
      onDrop={(e) => {
        e.preventDefault();
        dragCounterRef.current = 0;
        setDragHover(false);
        const files = Array.from(e.dataTransfer.files || []);
        if (files.length === 0) return;

        const modelFile = files.find((f) => /\.(ply|splat)$/i.test(f.name));
        if (modelFile) {
          onDropLocalModel(modelFile);
          return;
        }

        const mediaFiles = files.filter(
          (f) =>
            f.type.startsWith('image/') ||
            f.type.startsWith('video/') ||
            /\.(jpe?g|png|webp|bmp|jfif|tiff?|mp4|mov|avi|mkv|webm|m4v)$/i.test(f.name)
        );
        if (mediaFiles.length > 0 && onDropMediaFiles) {
          onDropMediaFiles(mediaFiles);
        }
      }}
      className="relative w-full h-full rounded-2xl overflow-hidden border border-white/10"
    >
      {/* Empty Welcome State */}
      {!modelUrl && loadingPct === null && (
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center px-6">
          <div className="w-14 h-14 rounded-2xl bg-sky-500/10 border border-sky-400/25 flex items-center justify-center mb-3">
            <Target className="w-7 h-7 text-sky-400" />
          </div>
          <h2 className="text-lg font-bold text-zinc-100">360° 纯净高斯查验视口</h2>
          <p className="text-xs text-zinc-400 max-w-md mt-1.5 leading-relaxed">
            在左侧上传多张环拍照片或一段 10–20 秒视频，系统将自动完成去糊挑帧、主体抠图、VGGT 免标定对齐与高精度 3DGS 重建。
            也可直接拖入本地 <code className="text-sky-300">.ply / .splat</code> 文件验货。
          </p>
        </div>
      )}

      {/* Top-Left Telemetry Badge + 6-Direction CAD Quick-View Bar */}
      {(statusBadge || modelUrl) && (
        <div className="absolute top-3.5 left-3.5 z-20 flex flex-col items-start gap-1.5">
          {statusBadge && (
            <div className="studio-panel px-2.5 py-1 rounded-xl text-[11px] font-mono text-zinc-200 border border-white/10 shadow-lg">
              {statusBadge}
            </div>
          )}
          {modelUrl && (
            <div className="studio-panel p-1 rounded-xl flex items-center gap-0.5 shadow-lg">
              {(
                [
                  ['front', '正'],
                  ['back', '后'],
                  ['left', '左'],
                  ['right', '右'],
                  ['top', '顶'],
                  ['bottom', '底'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => handleQuickView(key)}
                  title={`切换到${label}视图`}
                  className="px-2 py-0.5 rounded-lg text-[11px] font-semibold text-zinc-300 hover:text-white hover:bg-sky-500/25 cursor-pointer transition"
                >
                  {label}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Loading Indicator */}
      {loadingPct !== null && (
        <div className="pointer-events-none absolute top-4 left-1/2 -translate-x-1/2 z-20 studio-panel px-4 py-2 rounded-xl flex items-center gap-2 text-xs text-sky-300">
          <Loader2 className="w-4 h-4 animate-spin" />
          <span>加载 3D 高斯资产中 {loadingPct}%</span>
        </div>
      )}

      {/* Original vs 3DGS Reference Overlay when a Camera Frustum / Thumbnail is selected */}
      {selectedCam && showOriginalOverlay && (
        <div className="absolute top-4 right-4 z-20 studio-panel rounded-xl p-2.5 w-52 shadow-2xl">
          <div className="flex items-center justify-between text-[11px] mb-1.5">
            <span className="font-mono text-sky-300 font-semibold">
              视角对照 #{selectedCam.id + 1}
              {selectedCam.part_label ? ` · ${selectedCam.part_label}` : ''}
            </span>
            <button
              onClick={() => onSelectCamera(null)}
              className="text-zinc-400 hover:text-white text-[10px] cursor-pointer"
            >
              关闭
            </button>
          </div>
          <img
            src={selectedCam.raw_url}
            alt={selectedCam.name}
            className="w-full h-36 object-contain rounded-lg bg-black/50"
          />
          <div className="mt-1.5 text-[10px] text-zinc-400">
            主视口已飞入该原始拍摄机位，可直接对照几何与纹理拟合度
          </div>
        </div>
      )}

      {/* Drag Overlay */}
      {dragHover && (
        <div className="pointer-events-none absolute inset-0 z-30 bg-sky-500/15 backdrop-blur-sm border-2 border-dashed border-sky-400 flex flex-col items-center justify-center text-sky-100 px-6 text-center">
          <Upload className="w-10 h-10 mb-2 text-sky-300" />
          <div className="font-bold text-sm">
            {hasActiveProject
              ? '松开即可添加到当前项目补拍队列（也支持拖入 .PLY / .SPLAT 查验模型）'
              : '松开即可添加到新建项目素材列表（也支持拖入 .PLY / .SPLAT 查验模型）'}
          </div>
        </div>
      )}

      {/* Precision Inspection Toolbar (4 core tools only) */}
      <div className="absolute bottom-4 left-1/2 -translate-x-1/2 z-20 studio-panel rounded-2xl px-3 py-2 flex flex-wrap items-center gap-2 shadow-2xl">
        {/* 1. Background Switch (Proof of Clean Edges) */}
        <div className="flex items-center gap-1 pr-2 border-r border-white/10">
          {(['black', 'white', 'studio'] as ViewportBg[]).map((key) => (
            <button
              key={key}
              type="button"
              onClick={() => onChangeBg(key)}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold flex items-center gap-1.5 cursor-pointer transition ${
                bg === key
                  ? 'bg-sky-500/20 text-sky-300 border border-sky-400/40'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              <span
                className="w-2.5 h-2.5 rounded-full border border-white/25"
                style={{ backgroundColor: BG_MAP[key].hex }}
              />
              {BG_MAP[key].label}
            </button>
          ))}
        </div>

        {/* 2. 3D Camera Frustums + Original Comparison */}
        <button
          type="button"
          onClick={() => setShowCameras((v) => !v)}
          disabled={!camerasPayload}
          className={`px-2.5 py-1 rounded-lg text-xs font-semibold flex items-center gap-1.5 cursor-pointer transition disabled:opacity-35 ${
            showCameras && camerasPayload
              ? 'bg-amber-500/20 text-amber-300 border border-amber-400/40'
              : 'text-zinc-400 hover:text-white'
          }`}
        >
          <Camera className="w-3.5 h-3.5" />
          <span>相机机位</span>
        </button>

        {selectedCam && (
          <button
            type="button"
            onClick={() => setShowOriginalOverlay((v) => !v)}
            className="px-2.5 py-1 rounded-lg text-xs font-semibold bg-white/[0.06] text-zinc-200 flex items-center gap-1 cursor-pointer"
          >
            {showOriginalOverlay ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            <span>原图浮窗</span>
          </button>
        )}

        {/* 3. Auto 360° Turntable */}
        <button
          type="button"
          onClick={() => setAutoRotate((v) => !v)}
          className={`px-2.5 py-1 rounded-lg text-xs font-semibold flex items-center gap-1.5 cursor-pointer transition ${
            autoRotate
              ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-400/40'
              : 'text-zinc-400 hover:text-white'
          }`}
        >
          <RotateCw className={`w-3.5 h-3.5 ${autoRotate ? 'animate-spin' : ''}`} />
          <span>360° 展示台</span>
        </button>

        {/* 4. Center & Reset View */}
        <button
          type="button"
          onClick={handleResetView}
          className="px-2.5 py-1 rounded-lg text-xs font-semibold text-zinc-300 hover:text-white hover:bg-white/[0.08] flex items-center gap-1 cursor-pointer transition"
        >
          <Target className="w-3.5 h-3.5" />
          <span>居中重置</span>
        </button>

        {/* 5. PNG Snapshot */}
        <button
          type="button"
          disabled={!modelUrl}
          onClick={handleCaptureSnapshot}
          title="导出当前视角高清截图 (.png)"
          className="px-2.5 py-1 rounded-lg text-xs font-semibold text-zinc-300 hover:text-white hover:bg-white/[0.08] disabled:opacity-35 flex items-center gap-1 cursor-pointer transition"
        >
          <Aperture className="w-3.5 h-3.5 text-sky-300" />
          <span>截图</span>
        </button>
      </div>

      {/* Subtle Bottom-Left Interaction Hint */}
      <div className="pointer-events-none hidden xl:block absolute bottom-4 left-4 z-10 text-[10px] text-zinc-400/80 bg-black/35 px-2.5 py-1 rounded-lg border border-white/5">
        左键旋转 · 右键平移 · 滚轮缩放 · 拖入图片/模型
      </div>
    </div>
  );
};
