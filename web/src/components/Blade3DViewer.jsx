import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

function thermalColor(tNorm, isErrorMode = false) {
  const t = Math.max(0, Math.min(1, tNorm));
  const c = new THREE.Color();
  if (isErrorMode) {
    // Viridis-inspired: deep purple -> teal -> yellow
    c.setHSL(0.75 - t * 0.58, 0.82, 0.35 + t * 0.25);
  } else {
    // Thermal: blue (0.66) -> cyan -> green -> yellow -> red (0.0)
    c.setHSL((1 - t) * 0.66, 0.9, 0.52);
  }
  return c;
}

const CAMERA_PRESETS = {
  iso: { pos: [0.18, 0.14, 0.16], target: [0.04, 0.0, 0.06] },
  leading: { pos: [-0.14, 0.0, 0.06], target: [0.04, 0.0, 0.06] },
  tip: { pos: [0.04, 0.0, 0.26], target: [0.04, 0.0, 0.06] },
  side: { pos: [0.04, 0.2, 0.06], target: [0.04, 0.0, 0.06] },
};

export default function Blade3DViewer({
  coordinates,
  surfaceTris,
  values,
  sensors,
  colorRange,
  isErrorMode,
  selectedNodeIndex,
  onSelectNode,
}) {
  const mountRef = useRef(null);
  const sceneRefs = useRef({});
  const [wireframe, setWireframe] = useState(false);

  // Initialize Three.js scene, camera, renderer, and OrbitControls once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return undefined;

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 450;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x060b16);

    const camera = new THREE.PerspectiveCamera(44, width / height, 0.001, 10);
    camera.position.set(...CAMERA_PRESETS.iso.pos);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(...CAMERA_PRESETS.iso.target);
    controls.update();

    scene.add(new THREE.AmbientLight(0xffffff, 0.78));
    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.65);
    dirLight1.position.set(0.3, 0.4, 0.5);
    scene.add(dirLight1);
    const dirLight2 = new THREE.DirectionalLight(0x93c5fd, 0.35);
    dirLight2.position.set(-0.3, -0.2, -0.2);
    scene.add(dirLight2);

    // Subtle axes helper at origin (root leading edge)
    const axes = new THREE.AxesHelper(0.03);
    scene.add(axes);

    // Selection marker sphere
    const markerGeo = new THREE.SphereGeometry(0.0032, 16, 16);
    const markerMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const markerMesh = new THREE.Mesh(markerGeo, markerMat);
    markerMesh.visible = false;
    scene.add(markerMesh);

    const sensorGroup = new THREE.Group();
    scene.add(sensorGroup);

    sceneRefs.current = {
      scene,
      camera,
      renderer,
      controls,
      markerMesh,
      sensorGroup,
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

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 640;
      const h = container.clientHeight || 450;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    return () => {
      window.removeEventListener('resize', handleResize);
      cancelAnimationFrame(animId);
      controls.dispose();
      markerGeo.dispose();
      markerMat.dispose();
      renderer.dispose();
      sceneRefs.current = {};
    };
  }, []);

  // Build or update blade mesh geometry & vertex colors without resetting camera
  useEffect(() => {
    const { scene, bladeMesh } = sceneRefs.current;
    if (!scene || !coordinates?.length || !surfaceTris?.length || !values?.length) {
      return;
    }

    if (bladeMesh) {
      scene.remove(bladeMesh);
      bladeMesh.geometry.dispose();
      bladeMesh.material.dispose();
    }

    const minVal = colorRange ? colorRange[0] : Math.min(...values);
    const maxVal = colorRange ? colorRange[1] : Math.max(...values);
    const span = Math.max(maxVal - minVal, 1e-6);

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

        const col = thermalColor((values[idx] - minVal) / span, isErrorMode);
        colors[base] = col.r;
        colors[base + 1] = col.g;
        colors[base + 2] = col.b;
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geometry.computeVertexNormals();

    const material = new THREE.MeshPhongMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      shininess: 35,
      wireframe,
    });
    const mesh = new THREE.Mesh(geometry, material);
    scene.add(mesh);
    sceneRefs.current.bladeMesh = mesh;
    sceneRefs.current.triNodeMap = triNodeMap;
  }, [coordinates, surfaceTris, values, colorRange, isErrorMode, wireframe]);

  // Update simulated sensor spheres
  useEffect(() => {
    const { sensorGroup } = sceneRefs.current;
    if (!sensorGroup) return;

    while (sensorGroup.children.length > 0) {
      const child = sensorGroup.children[0];
      sensorGroup.remove(child);
      child.geometry.dispose();
      child.material.dispose();
    }

    if (sensors?.length) {
      const sGeo = new THREE.SphereGeometry(0.0021, 12, 12);
      const sMat = new THREE.MeshBasicMaterial({ color: 0xfef08a });
      sensors.forEach((s) => {
        const sphere = new THREE.Mesh(sGeo, sMat.clone());
        sphere.position.set(s.x_m, s.y_m, s.z_m);
        sensorGroup.add(sphere);
      });
      sGeo.dispose();
      sMat.dispose();
    }
  }, [sensors]);

  // Update selection marker position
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

  // Raycast click-to-inspect on blade surface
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

  const setCameraPreset = (key) => {
    const { camera, controls } = sceneRefs.current;
    const preset = CAMERA_PRESETS[key];
    if (!camera || !controls || !preset) return;
    camera.position.set(...preset.pos);
    controls.target.set(...preset.target);
    controls.update();
  };

  return (
    <div>
      <div className="viewer-toolbar">
        <button type="button" className="btn-ghost" onClick={() => setCameraPreset('iso')}>
          Reset / Iso View
        </button>
        <button type="button" className="btn-ghost" onClick={() => setCameraPreset('leading')}>
          Leading Edge
        </button>
        <button type="button" className="btn-ghost" onClick={() => setCameraPreset('tip')}>
          Tip View
        </button>
        <button type="button" className="btn-ghost" onClick={() => setCameraPreset('side')}>
          Span Side
        </button>
        <button
          type="button"
          className={`btn-ghost ${wireframe ? 'btn-active' : ''}`}
          onClick={() => setWireframe((w) => !w)}
        >
          {wireframe ? 'Solid Mesh' : 'Wireframe'}
        </button>
      </div>
      <div
        ref={mountRef}
        className="viewer-3d"
        onClick={handleCanvasClick}
        title="Drag to rotate, scroll to zoom, right-drag to pan, click blade to inspect coordinates & temperature"
      />
    </div>
  );
}
