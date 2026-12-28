import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

function thermalColor(tNorm) {
  const t = Math.max(0, Math.min(1, tNorm));
  const c = new THREE.Color();
  // Blue (0.66) -> Cyan -> Green -> Yellow -> Red (0.0)
  c.setHSL((1 - t) * 0.66, 0.9, 0.52);
  return c;
}

export default function Blade3DViewer({ coordinates, surfaceTris, values, sensors }) {
  const mountRef = useRef(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container || !coordinates?.length || !surfaceTris?.length || !values?.length) {
      return undefined;
    }

    const width = container.clientWidth || 600;
    const height = container.clientHeight || 440;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x060a14);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.001, 10);
    camera.position.set(0.18, 0.14, 0.16);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0.04, 0.0, 0.06);
    controls.update();

    scene.add(new THREE.AmbientLight(0xffffff, 0.75));
    const dirLight = new THREE.DirectionalLight(0xffffff, 0.65);
    dirLight.position.set(0.3, 0.4, 0.5);
    scene.add(dirLight);

    const minVal = Math.min(...values);
    const maxVal = Math.max(...values);
    const span = Math.max(maxVal - minVal, 1e-6);

    // Build non-indexed geometry for crisp per-vertex thermal coloring
    const positions = new Float32Array(surfaceTris.length * 9);
    const colors = new Float32Array(surfaceTris.length * 9);

    for (let i = 0; i < surfaceTris.length; i += 1) {
      const tri = surfaceTris[i];
      for (let j = 0; j < 3; j += 1) {
        const idx = tri[j];
        const pt = coordinates[idx];
        const base = i * 9 + j * 3;
        positions[base] = pt[0];
        positions[base + 1] = pt[1];
        positions[base + 2] = pt[2];

        const col = thermalColor((values[idx] - minVal) / span);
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
    });
    const bladeMesh = new THREE.Mesh(geometry, material);
    scene.add(bladeMesh);

    // Render simulated sensor locations as white/cyan spheres
    if (sensors?.length) {
      const sGeo = new THREE.SphereGeometry(0.0022, 12, 12);
      const sMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
      sensors.forEach((s) => {
        const sphere = new THREE.Mesh(sGeo, sMat);
        sphere.position.set(s.x_m, s.y_m, s.z_m);
        scene.add(sphere);
      });
    }

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 600;
      const h = container.clientHeight || 440;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    return () => {
      window.removeEventListener('resize', handleResize);
      cancelAnimationFrame(animId);
      controls.dispose();
      geometry.dispose();
      material.dispose();
      renderer.dispose();
    };
  }, [coordinates, surfaceTris, values, sensors]);

  return <div ref={mountRef} className="viewer-3d" />;
}
