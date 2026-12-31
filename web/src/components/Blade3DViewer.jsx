import React, { memo, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

function thermalColor(tNorm, isErrorMode = false, outColor = new THREE.Color()) {
  const t = Math.max(0, Math.min(1, tNorm));
  if (isErrorMode) {
    outColor.setHSL(0.75 - t * 0.58, 0.82, 0.36 + t * 0.24);
  } else {
    outColor.setHSL((1 - t) * 0.66, 0.88, 0.52);
  }
  return outColor;
}

const CAMERA_PRESETS = {
  iso: { label: 'Reset', pos: [0.18, 0.14, 0.16], target: [0.04, 0.0, 0.06] },
  leading: { label: 'Leading', pos: [-0.14, 0.0, 0.06], target: [0.04, 0.0, 0.06] },
  tip: { label: 'Tip', pos: [0.04, 0.0, 0.26], target: [0.04, 0.0, 0.06] },
  side: { label: 'Span', pos: [0.04, 0.2, 0.06], target: [0.04, 0.0, 0.06] },
};

function Blade3DViewer({
  coordinates,
  surfaceTris,
  values,
  sensors,
  colorRange,
  isErrorMode,
  unit,
  selectedNodeIndex,
  inspectedInfo,
  onSelectNode,
}) {
  const mountRef = useRef(null);
  const sceneRefs = useRef({});
  const cameraAnimRef = useRef(0);
  const [wireframe, setWireframe] = useState(false);
  const [activePreset, setActivePreset] = useState('iso');

  // 1. Initialize Three.js scene, camera, renderer, OrbitControls once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return undefined;

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 520;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x05070c);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.001, 10);
    camera.position.set(...CAMERA_PRESETS.iso.pos);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.target.set(...CAMERA_PRESETS.iso.target);
    controls.update();

    const cancelCamAnim = () => {
      if (cameraAnimRef.current) {
        cancelAnimationFrame(cameraAnimRef.current);
        cameraAnimRef.current = 0;
      }
    };
    controls.addEventListener('start', cancelCamAnim);

    scene.add(new THREE.AmbientLight(0xffffff, 0.8));
    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.65);
    dirLight1.position.set(0.3, 0.4, 0.5);
    scene.add(dirLight1);
    const dirLight2 = new THREE.DirectionalLight(0x93c5fd, 0.35);
    dirLight2.position.set(-0.3, -0.2, -0.2);
    scene.add(dirLight2);

    const axes = new THREE.AxesHelper(0.024);
    scene.add(axes);

    const markerGeo = new THREE.SphereGeometry(0.003, 18, 18);
    const markerMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const markerMesh = new THREE.Mesh(markerGeo, markerMat);
    markerMesh.visible = false;
    scene.add(markerMesh);

    const sensorGeo = new THREE.SphereGeometry(0.002, 12, 12);
    const sensorMat = new THREE.MeshBasicMaterial({ color: 0xfef08a });
    const sensorGroup = new THREE.Group();
    scene.add(sensorGroup);

    sceneRefs.current = {
      scene,
      camera,
      renderer,
      controls,
      markerMesh,
      sensorGroup,
      sensorGeo,
      sensorMat,
      bladeMesh: null,
      triNodeMap: [],
    };

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const resizeObserver = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth || 720;
      const h = container.clientHeight || 520;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    return () => {
      cancelCamAnim();
      controls.removeEventListener('start', cancelCamAnim);
      resizeObserver.disconnect();
      cancelAnimationFrame(animId);
      const { bladeMesh } = sceneRefs.current;
      if (bladeMesh) {
        bladeMesh.geometry.dispose();
        bladeMesh.material.dispose();
      }
      controls.dispose();
      markerGeo.dispose();
      markerMat.dispose();
      sensorGeo.dispose();
      sensorMat.dispose();
      renderer.dispose();
      sceneRefs.current = {};
    };
  }, []);

  // 2. Build blade geometry ONCE per mesh topology change
  useEffect(() => {
    const { scene, bladeMesh } = sceneRefs.current;
    if (!scene || !coordinates?.length || !surfaceTris?.length) return;

    if (bladeMesh) {
      scene.remove(bladeMesh);
      bladeMesh.geometry.dispose();
      bladeMesh.material.dispose();
    }

    const positions = new Float32Array(surfaceTris.length * 9);
    const colors = new Float32Array(surfaceTris.length * 9);
    const triNodeMap = new Int32Array(surfaceTris.length * 3);

    for (let i = 0; i < surfaceTris.length; i += 1) {
      const tri = surfaceTris[i];
      for (let j = 0; j < 3; j += 1) {
        const idx = tri[j];
        const pt = coordinates[idx];
        const base = i * 9 + j * 3;
        positions[base] = pt[0];
        positions[base + 1] = pt[1];
        positions[base + 2] = pt[2];
        triNodeMap[i * 3 + j] = idx;
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geometry.computeVertexNormals();

    const material = new THREE.MeshPhongMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      shininess: 32,
      wireframe,
    });
    const mesh = new THREE.Mesh(geometry, material);
    scene.add(mesh);
    sceneRefs.current.bladeMesh = mesh;
    sceneRefs.current.triNodeMap = triNodeMap;
  }, [coordinates, surfaceTris]);

  // 3. In-place vertex color update (zero geometry/normal recomputation on time change)
  useEffect(() => {
    const { bladeMesh, triNodeMap } = sceneRefs.current;
    if (!bladeMesh || !values?.length || !triNodeMap?.length) return;

    const colorAttr = bladeMesh.geometry.getAttribute('color');
    const colors = colorAttr.array;
    const minVal = colorRange ? colorRange[0] : Math.min(...values);
    const maxVal = colorRange ? colorRange[1] : Math.max(...values);
    const span = Math.max(maxVal - minVal, 1e-6);
    const tmpCol = new THREE.Color();

    for (let v = 0; v < triNodeMap.length; v += 1) {
      const nodeIdx = triNodeMap[v];
      thermalColor((values[nodeIdx] - minVal) / span, isErrorMode, tmpCol);
      const base = v * 3;
      colors[base] = tmpCol.r;
      colors[base + 1] = tmpCol.g;
      colors[base + 2] = tmpCol.b;
    }
    colorAttr.needsUpdate = true;
  }, [values, colorRange, isErrorMode, coordinates, surfaceTris]);

  // 4. In-place wireframe toggle
  useEffect(() => {
    const { bladeMesh } = sceneRefs.current;
    if (bladeMesh?.material) {
      bladeMesh.material.wireframe = wireframe;
    }
  }, [wireframe]);

  // 5. Sensor markers using shared geometry & material
  useEffect(() => {
    const { sensorGroup, sensorGeo, sensorMat } = sceneRefs.current;
    if (!sensorGroup || !sensorGeo || !sensorMat) return;

    while (sensorGroup.children.length > 0) {
      sensorGroup.remove(sensorGroup.children[0]);
    }
    if (sensors?.length) {
      sensors.forEach((s) => {
        const sphere = new THREE.Mesh(sensorGeo, sensorMat);
        sphere.position.set(s.x_m, s.y_m, s.z_m);
        sensorGroup.add(sphere);
      });
    }
  }, [sensors]);

  // 6. Selection marker update
  useEffect(() => {
    const { markerMesh } = sceneRefs.current;
    if (!markerMesh || !coordinates?.length) return;
    if (selectedNodeIndex !== null && selectedNodeIndex >= 0 && coordinates[selectedNodeIndex]) {
      const pt = coordinates[selectedNodeIndex];
      markerMesh.position.set(pt[0], pt[1], pt[2]);
      markerMesh.visible = true;
    } else {
      markerMesh.visible = false;
    }
  }, [selectedNodeIndex, coordinates]);

  const handleCanvasClick = (event) => {
    const { camera, renderer, bladeMesh, triNodeMap } = sceneRefs.current;
    if (!camera || !renderer || !bladeMesh || !onSelectNode) return;

    const rect = renderer.domElement.getBoundingClientRect();
    const mouse = new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1
    );

    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObject(bladeMesh);
    if (hits.length > 0) {
      const hit = hits[0];
      const faceIdx = hit.faceIndex;
      if (faceIdx !== undefined && triNodeMap.length > faceIdx * 3 + 2) {
        const candidates = [
          triNodeMap[faceIdx * 3],
          triNodeMap[faceIdx * 3 + 1],
          triNodeMap[faceIdx * 3 + 2],
        ];
        let bestIdx = candidates[0];
        let bestDist = Infinity;
        candidates.forEach((nodeIdx) => {
          const pt = coordinates[nodeIdx];
          const d = Math.hypot(
            pt[0] - hit.point.x,
            pt[1] - hit.point.y,
            pt[2] - hit.point.z
          );
          if (d < bestDist) {
            bestDist = d;
            bestIdx = nodeIdx;
          }
        });
        onSelectNode(bestIdx);
      }
    }
  };

  // Smooth cubic-eased camera preset transition
  const setCameraPreset = (key) => {
    const { camera, controls } = sceneRefs.current;
    const preset = CAMERA_PRESETS[key];
    if (!camera || !controls || !preset) return;
    setActivePreset(key);

    if (cameraAnimRef.current) cancelAnimationFrame(cameraAnimRef.current);
    const startPos = camera.position.clone();
    const startTarget = controls.target.clone();
    const endPos = new THREE.Vector3(...preset.pos);
    const endTarget = new THREE.Vector3(...preset.target);
    const duration = 260;
    const t0 = performance.now();

    const step = (now) => {
      const p = Math.min(1, (now - t0) / duration);
      const ease = 1 - (1 - p) ** 3;
      camera.position.lerpVectors(startPos, endPos, ease);
      controls.target.lerpVectors(startTarget, endTarget, ease);
      controls.update();
      if (p < 1) {
        cameraAnimRef.current = requestAnimationFrame(step);
      } else {
        cameraAnimRef.current = 0;
      }
    };
    cameraAnimRef.current = requestAnimationFrame(step);
  };

  return (
    <div>
      <div className="stage-3d-wrap">
        <div
          ref={mountRef}
          className="viewer-3d"
          onClick={handleCanvasClick}
          title="Drag to rotate · Scroll to zoom · Right-drag to pan · Click blade to inspect node"
        />

        <div className="hud-top-left">
          <div className="glass-pills">
            {Object.entries(CAMERA_PRESETS).map(([key, preset]) => (
              <button
                key={key}
                type="button"
                className={`hud-btn ${activePreset === key ? 'hud-btn-active' : ''}`}
                onClick={() => setCameraPreset(key)}
              >
                {preset.label}
              </button>
            ))}
            <button
              type="button"
              className={`hud-btn ${wireframe ? 'hud-btn-active' : ''}`}
              onClick={() => setWireframe((w) => !w)}
            >
              {wireframe ? 'Solid' : 'Wireframe'}
            </button>
          </div>
        </div>

        <div className="hud-bottom-left">
          <div className="hud-legend-title">
            <span>{isErrorMode ? 'Absolute error' : 'Temperature'} ({unit})</span>
            <span className="hud-sensor-note">● Sensors</span>
          </div>
          <div className={isErrorMode ? 'gradient-strip-err' : 'gradient-strip'} />
          <div className="legend-ticks">
            <span>{colorRange[0].toFixed(1)}</span>
            <span>{((colorRange[0] + colorRange[1]) / 2).toFixed(1)}</span>
            <span>{colorRange[1].toFixed(1)}</span>
          </div>
        </div>
      </div>

      {inspectedInfo && (
        <div className="inspector-bar">
          <span className="mono">
            Node #{inspectedInfo.nodeIndex} · {inspectedInfo.coordText}
          </span>
          <div className="inspector-vals mono">
            <span>PINN: <strong>{inspectedInfo.pinn.toFixed(2)} {unit}</strong></span>
            <span>FEM: <strong>{inspectedInfo.ref.toFixed(2)} {unit}</strong></span>
            <span>|ΔT|: <strong>{inspectedInfo.err.toFixed(2)} {unit}</strong></span>
          </div>
        </div>
      )}
    </div>
  );
}

export default memo(Blade3DViewer);
