import { useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import {
  OrbitControls,
  Environment,
  ContactShadows,
  Html,
  RoundedBox,
  Sky,
  Stars,
} from "@react-three/drei";
import * as THREE from "three";

const CAMERA_PRESETS = {
  OVERVIEW: { pos: [0.5, 9.2, 20.5], target: [0.2, 1.8, -0.5] },
  RENEWABLES: { pos: [-11.5, 5.8, 10.5], target: [-8.0, 2.2, -0.5] },
  PEM: { pos: [2.4, 4.2, 7.6], target: [2.2, 1.5, -0.4] },
  STORAGE: { pos: [11.5, 5.0, 8.2], target: [7.8, 1.6, 0.2] },
  SITE_MAP: { pos: [0.0, 24.5, 6.0], target: [0, 0, 0] },
};

const tagStyle = {
  background: "rgba(255, 255, 255, 0.94)",
  backdropFilter: "blur(6px)",
  padding: "3px 8px",
  borderRadius: "7px",
  border: "1px solid #cbd5e1",
  fontSize: "10.5px",
  color: "#0f172a",
  whiteSpace: "nowrap",
  boxShadow: "0 4px 12px rgba(15, 23, 42, 0.14)",
  pointerEvents: "none",
};

const sensorTagStyle = {
  background: "rgba(15, 23, 42, 0.88)",
  backdropFilter: "blur(4px)",
  padding: "2px 6px",
  borderRadius: "5px",
  border: "1px solid #38bdf8",
  fontSize: "9.5px",
  fontFamily: "monospace",
  color: "#f8fafc",
  whiteSpace: "nowrap",
  pointerEvents: "none",
};

function CameraRig({ preset, controlsRef }) {
  const { camera } = useThree();
  const isTransitioning = useRef(false);
  const lastPreset = useRef(preset);
  const targetPos = useRef(new THREE.Vector3());
  const targetLook = useRef(new THREE.Vector3());

  if (lastPreset.current !== preset) {
    lastPreset.current = preset;
    isTransitioning.current = true;
  }

  useFrame(() => {
    if (!isTransitioning.current || !controlsRef.current) return;
    const cfg = CAMERA_PRESETS[preset] || CAMERA_PRESETS.OVERVIEW;
    targetPos.current.set(...cfg.pos);
    targetLook.current.set(...cfg.target);

    camera.position.lerp(targetPos.current, 0.08);
    controlsRef.current.target.lerp(targetLook.current, 0.08);
    controlsRef.current.update();

    if (camera.position.distanceTo(targetPos.current) < 0.08) {
      isTransitioning.current = false;
    }
  });

  return null;
}

/* ---------------- Visible Sun / Moon, Drifting Clouds & Wind Streamlines ---------------- */
function AtmosphereAndWind({ isNight, isGoldenHour, sunVisualPos, windKw }) {
  const cloudsRef = useRef();
  const streaksRef = useRef();

  const clouds = useMemo(
    () => [
      { x: -24, y: 11.5, z: -20, s: 1.25 },
      { x: -11, y: 13.0, z: -26, s: 1.45 },
      { x: 3, y: 11.0, z: -22, s: 1.3 },
      { x: 16, y: 12.6, z: -25, s: 1.35 },
      { x: 28, y: 10.8, z: -19, s: 1.15 },
      { x: -18, y: 9.8, z: -14, s: 0.95 },
      { x: 12, y: 10.2, z: -15, s: 1.0 },
    ],
    []
  );

  const windStreaks = useMemo(
    () => [
      { x: -18, y: 4.2, z: -5.5, len: 3.4, speed: 1.1 },
      { x: -9, y: 6.2, z: -3.0, len: 4.2, speed: 1.35 },
      { x: 1, y: 5.4, z: -7.5, len: 3.8, speed: 1.0 },
      { x: -14, y: 2.8, z: 1.2, len: 2.8, speed: 1.2 },
      { x: 8, y: 7.2, z: -9.0, len: 4.0, speed: 1.15 },
      { x: -4, y: 8.2, z: -12.0, len: 4.5, speed: 0.95 },
      { x: 14, y: 4.8, z: -4.0, len: 3.2, speed: 1.25 },
    ],
    []
  );

  const windFactor = Math.max(0.35, windKw / 420);

  useFrame((_, delta) => {
    if (cloudsRef.current) {
      cloudsRef.current.children.forEach((cloud, idx) => {
        cloud.position.x += delta * (0.45 + (idx % 3) * 0.12) * Math.min(2.6, windFactor);
        if (cloud.position.x > 34) cloud.position.x = -34;
      });
    }
    if (streaksRef.current) {
      streaksRef.current.children.forEach((streak, idx) => {
        const cfg = windStreaks[idx];
        streak.position.x += delta * 5.2 * cfg.speed * Math.min(2.5, windFactor);
        if (streak.position.x > 24) streak.position.x = -24;
      });
    }
  });

  const cloudColor = isNight ? "#334155" : isGoldenHour ? "#fde6c4" : "#ffffff";

  return (
    <group>
      {/* Visible Glowing Sun or Moon */}
      {isNight ? (
        <group position={[16, 15, -34]}>
          <mesh>
            <sphereGeometry args={[1.4, 24, 24]} />
            <meshBasicMaterial color="#e2e8f0" />
          </mesh>
          <mesh>
            <sphereGeometry args={[2.1, 24, 24]} />
            <meshBasicMaterial color="#94a3b8" transparent opacity={0.18} />
          </mesh>
        </group>
      ) : (
        <group position={sunVisualPos}>
          <mesh>
            <sphereGeometry args={[1.65, 24, 24]} />
            <meshBasicMaterial color={isGoldenHour ? "#fb923c" : "#fef08a"} />
          </mesh>
          <mesh>
            <sphereGeometry args={[2.75, 24, 24]} />
            <meshBasicMaterial
              color={isGoldenHour ? "#fdba74" : "#fde047"}
              transparent
              opacity={0.28}
            />
          </mesh>
        </group>
      )}

      {/* Drifting Volumetric Clouds */}
      <group ref={cloudsRef}>
        {clouds.map((c, i) => (
          <group key={i} position={[c.x, c.y, c.z]} scale={c.s}>
            <mesh position={[0, 0, 0]}>
              <sphereGeometry args={[1.55, 16, 12]} />
              <meshStandardMaterial color={cloudColor} roughness={1} transparent opacity={isNight ? 0.35 : 0.92} />
            </mesh>
            <mesh position={[1.35, -0.22, 0.15]}>
              <sphereGeometry args={[1.15, 16, 12]} />
              <meshStandardMaterial color={cloudColor} roughness={1} transparent opacity={isNight ? 0.3 : 0.88} />
            </mesh>
            <mesh position={[-1.25, -0.28, -0.1]}>
              <sphereGeometry args={[1.05, 16, 12]} />
              <meshStandardMaterial color={cloudColor} roughness={1} transparent opacity={isNight ? 0.3 : 0.86} />
            </mesh>
            <mesh position={[0.4, 0.55, -0.15]}>
              <sphereGeometry args={[1.0, 16, 12]} />
              <meshStandardMaterial color={cloudColor} roughness={1} transparent opacity={isNight ? 0.3 : 0.9} />
            </mesh>
          </group>
        ))}
      </group>

      {/* Live Wind Flow Streamlines */}
      {windKw > 15 && (
        <group ref={streaksRef}>
          {windStreaks.map((w, i) => (
            <mesh key={i} position={[w.x, w.y, w.z]} rotation={[0, 0, Math.PI / 2]}>
              <cylinderGeometry args={[0.025, 0.025, w.len, 6]} />
              <meshBasicMaterial
                color={isNight ? "#7dd3fc" : "#ffffff"}
                transparent
                opacity={Math.min(0.55, 0.16 + windKw / 1400)}
              />
            </mesh>
          ))}
        </group>
      )}
    </group>
  );
}

/* ---------------- Swaying Nature Tree ---------------- */
function SwayingTree({ position, scale = 1, type = "pine", isNight, windKw, phase = 0 }) {
  const crownRef = useRef();

  useFrame(({ clock }) => {
    if (!crownRef.current) return;
    const strength = Math.min(0.085, 0.012 + (windKw / 1000) * 0.06);
    crownRef.current.rotation.z = Math.sin(clock.elapsedTime * (1.8 + windKw / 450) + phase) * strength;
  });

  return (
    <group position={position} scale={scale}>
      <mesh position={[0, 0.45, 0]} castShadow>
        <cylinderGeometry args={[0.09, 0.14, 0.9, 8]} />
        <meshStandardMaterial color="#6b4423" roughness={0.92} />
      </mesh>
      <group ref={crownRef} position={[0, 0.8, 0]}>
        {type === "pine" ? (
          <>
            <mesh position={[0, 0.65, 0]} castShadow>
              <coneGeometry args={[0.75, 1.6, 8]} />
              <meshStandardMaterial color={isNight ? "#163827" : "#3a7d44"} roughness={0.88} />
            </mesh>
            <mesh position={[0, 1.4, 0]} castShadow>
              <coneGeometry args={[0.56, 1.25, 8]} />
              <meshStandardMaterial color={isNight ? "#1c4530" : "#4a9352"} roughness={0.88} />
            </mesh>
            <mesh position={[0, 2.0, 0]} castShadow>
              <coneGeometry args={[0.36, 0.9, 8]} />
              <meshStandardMaterial color={isNight ? "#225239" : "#5ca864"} roughness={0.88} />
            </mesh>
          </>
        ) : (
          <>
            <mesh position={[0, 0.75, 0]} castShadow>
              <dodecahedronGeometry args={[0.72, 1]} />
              <meshStandardMaterial color={isNight ? "#1c422c" : "#569e50"} roughness={0.9} />
            </mesh>
            <mesh position={[0.32, 0.55, 0.2]} castShadow>
              <dodecahedronGeometry args={[0.48, 1]} />
              <meshStandardMaterial color={isNight ? "#183825" : "#67b25e"} roughness={0.9} />
            </mesh>
            <mesh position={[-0.28, 0.58, -0.18]} castShadow>
              <dodecahedronGeometry args={[0.5, 1]} />
              <meshStandardMaterial color={isNight ? "#1f4a32" : "#4b8c47"} roughness={0.9} />
            </mesh>
          </>
        )}
      </group>
    </group>
  );
}

/* ---------------- Green Valley Meadow, Rolling Hills & Forest Belt ---------------- */
function RealisticLandscape({ isNight, windKw }) {
  const hills = useMemo(
    () => [
      // Mid-ground lush rolling hills
      { pos: [-26, -1.8, -26], scale: [18, 5.8, 12], color: isNight ? "#12291f" : "#6ea864" },
      { pos: [-4, -2.0, -30], scale: [22, 6.8, 14], color: isNight ? "#10241c" : "#5f9a58" },
      { pos: [20, -1.8, -28], scale: [20, 6.2, 13], color: isNight ? "#12291f" : "#69a360" },
      { pos: [38, -2.2, -16], scale: [16, 5.0, 14], color: isNight ? "#11261d" : "#76ae6b" },
      { pos: [-38, -2.2, -14], scale: [16, 5.2, 14], color: isNight ? "#11261d" : "#72aa68" },
      // Distant mountain ridge backdrop
      { pos: [-20, -2.5, -52], scale: [34, 12.5, 16], color: isNight ? "#0d1c24" : "#7aa38e" },
      { pos: [16, -2.5, -54], scale: [36, 13.5, 16], color: isNight ? "#0c1922" : "#6e9887" },
    ],
    [isNight]
  );

  const trees = useMemo(
    () => [
      [-15.5, -8.0, 1.15, "pine"], [-13.8, -9.6, 0.95, "leafy"], [-11.5, -8.8, 1.05, "pine"],
      [-8.2, -10.5, 1.1, "leafy"], [-4.5, -9.8, 1.0, "pine"], [-1.2, -10.8, 1.2, "pine"],
      [2.8, -9.5, 0.95, "leafy"], [6.2, -10.4, 1.15, "pine"], [9.5, -9.2, 1.0, "leafy"],
      [13.4, -8.4, 1.2, "pine"], [15.2, -6.4, 1.0, "leafy"], [16.5, -2.5, 1.1, "pine"],
      [15.8, 2.2, 0.95, "leafy"], [14.8, 7.2, 1.1, "pine"], [12.8, 9.0, 0.9, "leafy"],
      [-15.8, -1.5, 1.05, "leafy"], [-16.2, 3.5, 1.15, "pine"], [-14.8, 7.4, 1.0, "leafy"],
      [-11.8, 9.2, 1.05, "pine"], [-6.5, 9.8, 0.95, "leafy"], [-1.5, 10.2, 0.9, "pine"],
    ],
    []
  );

  return (
    <group>
      {/* Lush Green Meadow Valley Floor */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.06, 0]} receiveShadow>
        <planeGeometry args={[240, 240]} />
        <meshStandardMaterial color={isNight ? "#152b1e" : "#7cb368"} roughness={0.95} />
      </mesh>

      {/* Subtle Natural Grass Variation Patches */}
      {[
        [-16, -0.05, -14, 14, 10],
        [14, -0.05, -15, 16, 11],
        [-18, -0.05, 8, 12, 9],
        [18, -0.05, 6, 13, 10],
      ].map(([x, y, z, w, d], i) => (
        <mesh key={i} rotation={[-Math.PI / 2, 0, 0]} position={[x, y, z]} receiveShadow>
          <circleGeometry args={[w * 0.65, 24]} />
          <meshStandardMaterial color={isNight ? "#193324" : "#87be72"} roughness={0.96} />
        </mesh>
      ))}

      {/* Layered Green Hills & Distant Ridges */}
      {hills.map((h, i) => (
        <mesh key={i} position={h.pos} scale={h.scale} receiveShadow>
          <sphereGeometry args={[1, 28, 18]} />
          <meshStandardMaterial color={h.color} roughness={0.94} />
        </mesh>
      ))}

      {/* Wind-Swaying Shelterbelt Trees */}
      {trees.map(([x, z, s, type], idx) => (
        <SwayingTree
          key={idx}
          position={[x, 0, z]}
          scale={s}
          type={type}
          isNight={isNight}
          windKw={windKw}
          phase={idx * 0.7}
        />
      ))}
    </group>
  );
}

/* ---------------- Enclosed Industrial Compound, Fence, Blast Wall, Substation & Pipe Rack ---------------- */
function IndustrialCompound({ isNight }) {
  const fencePosts = useMemo(() => {
    const posts = [];
    for (let x = -10.5; x <= 11.5; x += 2.2) {
      posts.push([x, -6.2]);
      if (x < 4.5 || x > 9.5) posts.push([x, 6.2]);
    }
    for (let z = -4.2; z <= 4.2; z += 2.1) {
      posts.push([-10.5, z]);
      posts.push([11.5, z]);
    }
    return posts;
  }, []);

  const floodlights = useMemo(
    () => [
      [-10.1, -5.8],
      [11.1, -5.8],
      [-10.1, 5.8],
      [11.1, 5.8],
    ],
    []
  );

  return (
    <group>
      {/* Compacted Industrial Gravel Apron */}
      <mesh position={[0.5, 0.0, 0]} receiveShadow>
        <boxGeometry args={[22.6, 0.06, 13.0]} />
        <meshStandardMaterial color={isNight ? "#26303d" : "#cbd5e1"} roughness={0.95} />
      </mesh>

      {/* Reinforced Concrete Equipment Pads */}
      <mesh position={[2.2, 0.05, -0.4]} receiveShadow>
        <boxGeometry args={[5.8, 0.08, 5.2]} />
        <meshStandardMaterial color={isNight ? "#334155" : "#e2e8f0"} roughness={0.85} />
      </mesh>
      <mesh position={[-2.8, 0.05, -1.4]} receiveShadow>
        <boxGeometry args={[3.8, 0.08, 3.0]} />
        <meshStandardMaterial color={isNight ? "#334155" : "#e2e8f0"} roughness={0.85} />
      </mesh>
      <mesh position={[7.8, 0.05, -1.0]} receiveShadow>
        <boxGeometry args={[4.6, 0.08, 4.4]} />
        <meshStandardMaterial color={isNight ? "#334155" : "#e2e8f0"} roughness={0.85} />
      </mesh>

      {/* Paved Logistics & Tube-Trailer Service Road */}
      <mesh position={[0.5, 0.04, 4.5]} receiveShadow>
        <boxGeometry args={[22.0, 0.05, 2.5]} />
        <meshStandardMaterial color={isNight ? "#1e293b" : "#475569"} roughness={0.9} />
      </mesh>
      <mesh position={[7.0, 0.04, 9.2]} receiveShadow>
        <boxGeometry args={[3.4, 0.05, 7.2]} />
        <meshStandardMaterial color={isNight ? "#1e293b" : "#475569"} roughness={0.9} />
      </mesh>
      {[-8, -5, -2, 1, 4, 7, 10].map((x) => (
        <mesh key={x} position={[x, 0.072, 4.5]} rotation={[-Math.PI / 2, 0, 0]}>
          <planeGeometry args={[1.2, 0.12]} />
          <meshStandardMaterial color="#f8fafc" roughness={0.8} />
        </mesh>
      ))}

      {/* Safety Yellow Walkway Striping */}
      <mesh position={[2.2, 0.095, 2.15]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[5.6, 0.12]} />
        <meshStandardMaterial color="#eab308" />
      </mesh>
      <mesh position={[7.8, 0.095, 1.15]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[4.4, 0.12]} />
        <meshStandardMaterial color="#eab308" />
      </mesh>

      {/* Perimeter Security Fence Posts & Wire Mesh */}
      {fencePosts.map(([x, z], i) => (
        <mesh key={i} position={[x, 0.75, z]} castShadow>
          <cylinderGeometry args={[0.035, 0.035, 1.5, 6]} />
          <meshStandardMaterial color="#64748b" metalness={0.6} roughness={0.4} />
        </mesh>
      ))}
      {[
        { pos: [0.5, 0.75, -6.2], args: [22.0, 1.35, 0.04] },
        { pos: [-10.5, 0.75, 0.0], args: [0.04, 1.35, 12.4] },
        { pos: [11.5, 0.75, 0.0], args: [0.04, 1.35, 12.4] },
        { pos: [-3.0, 0.75, 6.2], args: [15.0, 1.35, 0.04] },
        { pos: [10.5, 0.75, 6.2], args: [2.0, 1.35, 0.04] },
      ].map((panel, i) => (
        <mesh key={i} position={panel.pos}>
          <boxGeometry args={panel.args} />
          <meshStandardMaterial color="#94a3b8" transparent opacity={0.22} metalness={0.5} roughness={0.5} />
        </mesh>
      ))}
      <mesh position={[4.7, 0.8, 6.2]} castShadow>
        <boxGeometry args={[0.25, 1.6, 0.25]} />
        <meshStandardMaterial color="#eab308" metalness={0.4} roughness={0.4} />
      </mesh>
      <mesh position={[9.3, 0.8, 6.2]} castShadow>
        <boxGeometry args={[0.25, 1.6, 0.25]} />
        <meshStandardMaterial color="#eab308" metalness={0.4} roughness={0.4} />
      </mesh>

      {/* NFPA 2 Reinforced Concrete Blast / Fire Separation Wall */}
      <group position={[5.25, 0, -0.8]}>
        <mesh position={[0, 1.55, 0]} castShadow receiveShadow>
          <boxGeometry args={[0.32, 3.1, 4.6]} />
          <meshStandardMaterial color="#94a3b8" roughness={0.85} metalness={0.1} />
        </mesh>
        <mesh position={[0, 3.14, 0]}>
          <boxGeometry args={[0.42, 0.1, 4.7]} />
          <meshStandardMaterial color="#64748b" roughness={0.7} />
        </mesh>
        <mesh position={[0.17, 0.45, 0]}>
          <boxGeometry args={[0.02, 0.22, 4.4]} />
          <meshStandardMaterial color="#f59e0b" />
        </mesh>
      </group>

      {/* Overhead Steel Pipe Rack Supports */}
      {[-0.8, 0.15, 4.75, 5.85].map((x, i) => (
        <group key={i} position={[x, 0, 1.4]}>
          <mesh position={[0, 1.15, -0.3]} castShadow>
            <boxGeometry args={[0.1, 2.3, 0.1]} />
            <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.35} />
          </mesh>
          <mesh position={[0, 1.15, 0.3]} castShadow>
            <boxGeometry args={[0.1, 2.3, 0.1]} />
            <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.35} />
          </mesh>
          <mesh position={[0, 2.2, 0]} castShadow>
            <boxGeometry args={[0.12, 0.12, 0.78]} />
            <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.35} />
          </mesh>
        </group>
      ))}

      {/* Enclosed SCADA Control Room & MV Transformer Substation */}
      <group position={[-2.8, 0.06, 2.1]}>
        <RoundedBox args={[3.2, 1.9, 2.0]} radius={0.05} position={[0, 0.95, 0]} castShadow receiveShadow>
          <meshStandardMaterial color="#cbd5e1" roughness={0.65} metalness={0.2} />
        </RoundedBox>
        <mesh position={[0, 1.96, 0]} castShadow>
          <boxGeometry args={[3.4, 0.14, 2.2]} />
          <meshStandardMaterial color="#334155" metalness={0.5} roughness={0.4} />
        </mesh>
        <mesh position={[0, 1.15, 1.01]}>
          <planeGeometry args={[2.1, 0.65]} />
          <meshStandardMaterial
            color={isNight ? "#38bdf8" : "#1e3a5f"}
            emissive={isNight ? "#0ea5e9" : "#0284c7"}
            emissiveIntensity={isNight ? 0.9 : 0.18}
            metalness={0.8}
            roughness={0.15}
          />
        </mesh>
        <group position={[2.0, 0, -0.1]}>
          <mesh position={[0, 0.65, 0]} castShadow>
            <boxGeometry args={[0.95, 1.3, 1.15]} />
            <meshStandardMaterial color="#475569" metalness={0.6} roughness={0.4} />
          </mesh>
          {[-0.25, 0, 0.25].map((zOff, idx) => (
            <mesh key={idx} position={[0, 1.5, zOff]}>
              <cylinderGeometry args={[0.06, 0.08, 0.45, 10]} />
              <meshStandardMaterial color="#9a3412" roughness={0.3} />
            </mesh>
          ))}
        </group>
      </group>

      {/* Perimeter Floodlight Masts */}
      {floodlights.map(([x, z], i) => (
        <group key={i} position={[x, 0, z]}>
          <mesh position={[0, 2.6, 0]} castShadow>
            <cylinderGeometry args={[0.05, 0.08, 5.2, 8]} />
            <meshStandardMaterial color="#64748b" metalness={0.7} roughness={0.3} />
          </mesh>
          <mesh position={[0, 5.2, 0]}>
            <boxGeometry args={[0.45, 0.18, 0.22]} />
            <meshStandardMaterial
              color={isNight ? "#fef9c3" : "#334155"}
              emissive={isNight ? "#fef08a" : "#000000"}
              emissiveIntensity={isNight ? 2.2 : 0}
            />
          </mesh>
          {isNight && <pointLight position={[0, 4.9, 0]} intensity={1.8} distance={14} color="#fef08a" />}
        </group>
      ))}
    </group>
  );
}

/* ---------------- Wind Turbine ---------------- */
function WindTurbine({ position, windKw, showLabels, onSelect, scale = 1, isSecondary = false }) {
  const rotorRef = useRef();
  const rpmSpeed = Math.max(0.4, (windKw / 650) * 3.4);

  useFrame((_, delta) => {
    if (rotorRef.current) {
      rotorRef.current.rotation.z -= delta * rpmSpeed;
    }
  });

  return (
    <group
      position={position}
      scale={scale}
      onClick={(e) => {
        e.stopPropagation();
        onSelect("WIND");
      }}
    >
      <mesh position={[0, 0.12, 0]} receiveShadow>
        <cylinderGeometry args={[0.75, 0.95, 0.24, 16]} />
        <meshStandardMaterial color="#94a3b8" roughness={0.85} />
      </mesh>
      <mesh position={[0, 3.0, 0]} castShadow>
        <cylinderGeometry args={[0.18, 0.34, 5.8, 18]} />
        <meshStandardMaterial color="#f1f5f9" metalness={0.3} roughness={0.35} />
      </mesh>
      <RoundedBox args={[0.58, 0.52, 1.35]} radius={0.08} position={[0, 5.95, -0.18]} castShadow>
        <meshStandardMaterial color="#f8fafc" metalness={0.3} roughness={0.3} />
      </RoundedBox>
      <mesh position={[0, 6.28, -0.55]}>
        <sphereGeometry args={[0.07, 10, 10]} />
        <meshStandardMaterial color="#ef4444" emissive="#ef4444" emissiveIntensity={1.8} />
      </mesh>
      <group ref={rotorRef} position={[0, 5.95, 0.56]}>
        <mesh rotation={[Math.PI / 2, 0, 0]} castShadow>
          <coneGeometry args={[0.22, 0.48, 16]} />
          <meshStandardMaterial color="#f1f5f9" metalness={0.3} roughness={0.3} />
        </mesh>
        {[0, (2 * Math.PI) / 3, (4 * Math.PI) / 3].map((angle, i) => (
          <group key={i} rotation={[0, 0, angle]}>
            <mesh position={[0, 1.35, 0]} rotation={[0, 0.18, 0]} castShadow>
              <boxGeometry args={[0.17, 2.55, 0.04]} />
              <meshStandardMaterial color="#ffffff" metalness={0.2} roughness={0.25} />
            </mesh>
          </group>
        ))}
      </group>
      {showLabels && !isSecondary && (
        <Html position={[0, 7.6, 0]} center distanceFactor={19}>
          <div style={tagStyle}>
            Wind · <b>{windKw.toFixed(0)} kW</b>
          </div>
        </Html>
      )}
    </group>
  );
}

/* ---------------- Solar PV Array Yard ---------------- */
function SolarFarm({ position, solarKw, showLabels, onSelect }) {
  const glow = Math.min(1, solarKw / 700);
  const rows = [
    [-1.4, -0.75], [0, -0.75], [1.4, -0.75],
    [-1.4, 0.65], [0, 0.65], [1.4, 0.65],
  ];

  return (
    <group
      position={position}
      onClick={(e) => {
        e.stopPropagation();
        onSelect("SOLAR");
      }}
    >
      <mesh position={[0, 0.04, 0]} receiveShadow>
        <boxGeometry args={[4.4, 0.05, 2.8]} />
        <meshStandardMaterial color="#cbd5e1" roughness={0.95} />
      </mesh>
      {rows.map(([x, z], i) => (
        <group key={i} position={[x, 0.06, z]}>
          <mesh position={[0, 0.25, 0]} castShadow>
            <cylinderGeometry args={[0.04, 0.05, 0.5, 8]} />
            <meshStandardMaterial color="#64748b" metalness={0.7} roughness={0.35} />
          </mesh>
          <mesh position={[0, 0.52, 0]} rotation={[0.42, 0, 0]} castShadow>
            <boxGeometry args={[1.18, 0.05, 0.92]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.6} roughness={0.3} />
          </mesh>
          <mesh position={[0, 0.55, 0]} rotation={[0.42, 0, 0]}>
            <boxGeometry args={[1.12, 0.02, 0.86]} />
            <meshStandardMaterial
              color="#1e3a8a"
              emissive="#0284c7"
              emissiveIntensity={0.08 + glow * 0.55}
              metalness={0.82}
              roughness={0.12}
            />
          </mesh>
        </group>
      ))}
      <mesh position={[1.9, 0.45, -0.9]} castShadow>
        <boxGeometry args={[0.35, 0.75, 0.3]} />
        <meshStandardMaterial color="#f59e0b" metalness={0.3} roughness={0.4} />
      </mesh>
      {showLabels && (
        <Html position={[0, 1.85, 1.0]} center distanceFactor={19}>
          <div style={tagStyle}>
            Solar PV · <b>{solarKw.toFixed(0)} kW</b>
          </div>
        </Html>
      )}
    </group>
  );
}

/* ---------------- Containerized BESS ---------------- */
function BESSContainer({ position, socPct, bessKw, showLabels, onSelect }) {
  const barHeight = Math.max(0.08, (socPct / 100) * 1.25);

  return (
    <group
      position={position}
      onClick={(e) => {
        e.stopPropagation();
        onSelect("BESS");
      }}
    >
      <RoundedBox args={[2.9, 1.75, 1.65]} radius={0.05} position={[0, 0.96, 0]} castShadow receiveShadow>
        <meshStandardMaterial color="#e2e8f0" metalness={0.35} roughness={0.4} />
      </RoundedBox>
      <mesh position={[0, 1.55, 0.835]}>
        <boxGeometry args={[2.8, 0.16, 0.02]} />
        <meshStandardMaterial color="#0f766e" roughness={0.4} />
      </mesh>
      {[-0.7, 0.7].map((x, i) => (
        <mesh key={i} position={[x, 2.0, 0]} castShadow>
          <boxGeometry args={[0.85, 0.34, 1.1]} />
          <meshStandardMaterial color="#64748b" metalness={0.5} roughness={0.4} />
        </mesh>
      ))}
      <mesh position={[-1.08, 0.96, 0.835]}>
        <boxGeometry args={[0.2, 1.32, 0.04]} />
        <meshStandardMaterial color="#0f172a" />
      </mesh>
      <mesh position={[-1.08, 0.34 + barHeight / 2, 0.86]}>
        <boxGeometry args={[0.13, barHeight, 0.03]} />
        <meshStandardMaterial color="#22c55e" emissive="#22c55e" emissiveIntensity={1.1} />
      </mesh>
      {showLabels && (
        <Html position={[-0.9, 3.05, -0.3]} center distanceFactor={19}>
          <div style={tagStyle}>
            BESS · <b>{socPct.toFixed(1)}%</b> ({bessKw >= 0 ? "+" : ""}
            {bessKw.toFixed(0)} kW)
          </div>
        </Html>
      )}
    </group>
  );
}

/* ---------------- Rising H2 Gas Bubbles Animation Helper ---------------- */
function RisingBubbles({ position, radius = 0.25, height = 1.2, active = true, color = "#7dd3fc", count = 8 }) {
  const groupRef = useRef();
  const seeds = useMemo(
    () =>
      Array.from({ length: count }, (_, i) => ({
        angle: (i / count) * Math.PI * 2,
        r: (0.25 + (i % 3) * 0.25) * radius,
        offset: i / count,
        speed: 0.45 + (i % 4) * 0.12,
      })),
    [count, radius]
  );

  useFrame(({ clock }) => {
    if (!groupRef.current || !active) return;
    const t = clock.elapsedTime;
    groupRef.current.children.forEach((b, i) => {
      const s = seeds[i];
      const y = ((t * s.speed + s.offset) % 1) * height;
      b.position.set(Math.cos(s.angle + t * 0.8) * s.r, y, Math.sin(s.angle + t * 0.8) * s.r);
    });
  });

  if (!active) return null;

  return (
    <group ref={groupRef} position={position}>
      {seeds.map((_, i) => (
        <mesh key={i}>
          <sphereGeometry args={[0.048, 8, 8]} />
          <meshStandardMaterial color={color} emissive={color} emissiveIntensity={1.8} />
        </mesh>
      ))}
    </group>
  );
}

/* ---------------- Enclosed Cutaway PEM Electrolyzer Process Hall ---------------- */
function PEMElectrolyzerHall({ position, mode, stackKw, h2Rate, showLabels, enclosedRoof, onSelect }) {
  const statusColor =
    mode === "FAULT_FALLBACK" ? "#ef4444" : mode === "WARNING_OOD" ? "#f97316" : "#10b981";
  const fanRef = useRef();
  const cellsRef = useRef();
  const isActive = stackKw > 20;

  useFrame(({ clock }, delta) => {
    if (fanRef.current && isActive) {
      fanRef.current.rotation.y += delta * Math.min(10, 2.2 + stackKw / 140);
    }
    if (cellsRef.current) {
      const pulse = isActive ? 0.22 + Math.sin(clock.elapsedTime * 4.5) * 0.14 : 0.04;
      cellsRef.current.children.forEach((m) => {
        if (m.material) m.material.emissiveIntensity = pulse;
      });
    }
  });

  return (
    <group
      position={position}
      onClick={(e) => {
        e.stopPropagation();
        onSelect("PEM");
      }}
    >
      {/* Structural Steel Columns */}
      {[
        [-2.25, -1.9], [2.25, -1.9], [-2.25, 1.9], [2.25, 1.9],
      ].map(([x, z], i) => (
        <mesh key={i} position={[x, 1.75, z]} castShadow>
          <boxGeometry args={[0.16, 3.4, 0.16]} />
          <meshStandardMaterial color="#334155" metalness={0.7} roughness={0.35} />
        </mesh>
      ))}

      {/* Back & Left Enclosed Industrial Walls */}
      <mesh position={[0, 1.75, -1.92]} castShadow receiveShadow>
        <boxGeometry args={[4.6, 3.35, 0.12]} />
        <meshStandardMaterial color="#cbd5e1" metalness={0.4} roughness={0.5} />
      </mesh>
      <mesh position={[-2.27, 1.75, 0]} castShadow receiveShadow>
        <boxGeometry args={[0.12, 3.35, 3.8]} />
        <meshStandardMaterial color="#dbe4ee" metalness={0.35} roughness={0.55} />
      </mesh>

      {/* Safety-Glass Front & Right Cutaway Walls */}
      <mesh position={[2.27, 1.75, 0]}>
        <boxGeometry args={[0.06, 3.25, 3.7]} />
        <meshStandardMaterial color="#bae6fd" transparent opacity={enclosedRoof ? 0.3 : 0.12} metalness={0.85} roughness={0.1} />
      </mesh>
      <mesh position={[0, 1.75, 1.92]}>
        <boxGeometry args={[4.4, 3.25, 0.05]} />
        <meshStandardMaterial color="#e0f2fe" transparent opacity={enclosedRoof ? 0.25 : 0.1} metalness={0.85} roughness={0.08} />
      </mesh>

      {/* Roof Trusses & Toggleable Roof */}
      {[-1.8, 0, 1.8].map((z, i) => (
        <mesh key={i} position={[0, 3.45, z]} castShadow>
          <boxGeometry args={[4.7, 0.14, 0.14]} />
          <meshStandardMaterial color="#334155" metalness={0.7} roughness={0.35} />
        </mesh>
      ))}
      <mesh position={[0, 3.55, 0]} castShadow>
        <boxGeometry args={[4.85, 0.12, 4.1]} />
        <meshStandardMaterial
          color="#475569"
          metalness={0.5}
          roughness={0.4}
          transparent={!enclosedRoof}
          opacity={enclosedRoof ? 0.96 : 0.16}
        />
      </mesh>

      {/* Overhead Maintenance Crane */}
      <mesh position={[0, 2.95, 0.35]}>
        <boxGeometry args={[4.2, 0.16, 0.22]} />
        <meshStandardMaterial color="#eab308" metalness={0.4} roughness={0.4} />
      </mesh>

      {/* H2 Vent Stack & Spinning Dry-Cooler Fan */}
      <mesh position={[1.55, 4.25, -1.25]} castShadow>
        <cylinderGeometry args={[0.12, 0.16, 1.45, 14]} />
        <meshStandardMaterial color="#94a3b8" metalness={0.75} roughness={0.3} />
      </mesh>
      <group position={[-1.1, 3.85, -1.1]}>
        <mesh castShadow>
          <boxGeometry args={[1.45, 0.45, 1.1]} />
          <meshStandardMaterial color="#64748b" metalness={0.5} roughness={0.4} />
        </mesh>
        <group ref={fanRef} position={[0, 0.25, 0]}>
          <mesh>
            <boxGeometry args={[0.85, 0.04, 0.14]} />
            <meshStandardMaterial color="#0f172a" />
          </mesh>
          <mesh rotation={[0, Math.PI / 2, 0]}>
            <boxGeometry args={[0.85, 0.04, 0.14]} />
            <meshStandardMaterial color="#0f172a" />
          </mesh>
        </group>
      </group>

      {/* Internal 200-Cell PEM Electrolyzer Skid */}
      <group position={[-0.25, 0.1, 0.1]}>
        <mesh position={[0, 0.16, 0]} castShadow>
          <boxGeometry args={[2.8, 0.32, 1.75]} />
          <meshStandardMaterial color="#1e293b" metalness={0.65} roughness={0.4} />
        </mesh>
        {[-1.08, 1.08].map((x, i) => (
          <mesh key={i} position={[x, 1.05, 0]} castShadow>
            <boxGeometry args={[0.16, 1.45, 1.25]} />
            <meshStandardMaterial color="#334155" metalness={0.8} roughness={0.25} />
          </mesh>
        ))}
        <group ref={cellsRef}>
          {[-0.78, -0.52, -0.26, 0.0, 0.26, 0.52, 0.78].map((x, i) => (
            <mesh key={i} position={[x, 1.05, 0]} castShadow>
              <boxGeometry args={[0.18, 1.32, 1.12]} />
              <meshStandardMaterial color="#0f766e" emissive={statusColor} emissiveIntensity={0.22} metalness={0.65} roughness={0.28} />
            </mesh>
          ))}
        </group>
        <mesh position={[0, 1.82, 0.35]}>
          <boxGeometry args={[2.4, 0.08, 0.1]} />
          <meshStandardMaterial color="#b45309" metalness={0.9} roughness={0.2} />
        </mesh>
        <mesh position={[0, 1.82, -0.35]}>
          <boxGeometry args={[2.4, 0.08, 0.1]} />
          <meshStandardMaterial color="#b45309" metalness={0.9} roughness={0.2} />
        </mesh>
      </group>

      {/* Gas-Liquid H2 Separator with Live Rising Electrolysis Bubbles */}
      <group position={[1.55, 0.1, 0.4]}>
        <mesh position={[0, 0.85, 0]} castShadow>
          <cylinderGeometry args={[0.3, 0.3, 1.45, 18]} />
          <meshStandardMaterial color="#38bdf8" transparent opacity={0.35} metalness={0.6} roughness={0.15} />
        </mesh>
        <RisingBubbles position={[0, 0.18, 0]} radius={0.2} height={1.25} active={h2Rate > 0.2} color="#38bdf8" count={8} />
      </group>

      {/* Hall Status Beacon */}
      <mesh position={[-2.05, 3.68, 1.75]}>
        <sphereGeometry args={[0.14, 16, 16]} />
        <meshStandardMaterial color={statusColor} emissive={statusColor} emissiveIntensity={2.0} />
      </mesh>

      {showLabels && (
        <Html position={[0, 5.25, 0]} center distanceFactor={19}>
          <div style={{ ...tagStyle, borderLeft: `4px solid ${statusColor}` }}>
            PEM Process Hall · <b>{mode}</b>
            <br />
            {stackKw.toFixed(0)} kW · {h2Rate.toFixed(2)} kg/hr
          </div>
        </Html>
      )}
    </group>
  );
}

/* ---------------- High-Pressure H2 Storage Bay & Docked Tube Trailer ---------------- */
function HydrogenStorageBay({ position, fillPct, pressureBar, h2Rate, showLabels, onSelect }) {
  const fillH = Math.max(0.12, (fillPct / 100) * 2.15);

  return (
    <group
      position={position}
      onClick={(e) => {
        e.stopPropagation();
        onSelect("STORAGE");
      }}
    >
      {/* Open-Sided Weather Canopy */}
      {[
        [-1.8, -1.3], [1.8, -1.3], [-1.8, 1.3], [1.8, 1.3],
      ].map(([x, z], i) => (
        <mesh key={i} position={[x, 1.75, z]} castShadow>
          <cylinderGeometry args={[0.07, 0.07, 3.5, 10]} />
          <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.35} />
        </mesh>
      ))}
      <mesh position={[0, 3.55, 0]} castShadow>
        <boxGeometry args={[4.0, 0.12, 3.0]} />
        <meshStandardMaterial color="#64748b" metalness={0.55} roughness={0.4} />
      </mesh>

      {/* 3 High-Pressure 350-Bar Storage Vessels with Live H2 Flow Bubbles */}
      {[-1.1, 0, 1.1].map((x, i) => (
        <group key={i} position={[x, 0.08, 0]}>
          <mesh position={[0, 0.2, 0]} castShadow>
            <cylinderGeometry args={[0.48, 0.52, 0.4, 20]} />
            <meshStandardMaterial color="#334155" metalness={0.7} roughness={0.4} />
          </mesh>
          <mesh position={[0, 1.55, 0]} castShadow>
            <cylinderGeometry args={[0.46, 0.46, 2.35, 24]} />
            <meshStandardMaterial color="#e2e8f0" metalness={0.55} roughness={0.25} transparent opacity={0.38} />
          </mesh>
          <mesh position={[0, 2.72, 0]} castShadow>
            <sphereGeometry args={[0.46, 20, 14, 0, Math.PI * 2, 0, Math.PI / 2]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.7} roughness={0.25} />
          </mesh>
          <mesh position={[0, 0.42 + fillH / 2, 0]}>
            <cylinderGeometry args={[0.38, 0.38, fillH, 22]} />
            <meshStandardMaterial color="#38bdf8" emissive="#0ea5e9" emissiveIntensity={0.55} transparent opacity={0.85} />
          </mesh>
          <RisingBubbles position={[0, 0.45, 0]} radius={0.24} height={Math.max(0.3, fillH - 0.1)} active={h2Rate > 0.2} color="#e0f2fe" count={5} />
        </group>
      ))}

      <mesh position={[0, 3.22, 0]} rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.06, 0.06, 2.6, 12]} />
        <meshStandardMaterial color="#0284c7" metalness={0.75} roughness={0.25} />
      </mesh>

      {/* Docked H2 Tube-Trailer Transport Truck */}
      <group position={[-0.2, 0.08, 4.9]}>
        <mesh position={[0.45, 0.42, 0]} castShadow>
          <boxGeometry args={[3.4, 0.18, 1.25]} />
          <meshStandardMaterial color="#334155" metalness={0.6} roughness={0.4} />
        </mesh>
        {[-0.32, 0, 0.32].map((zOff, idx) => (
          <mesh key={idx} position={[0.5, 0.78, zOff]} rotation={[0, 0, Math.PI / 2]} castShadow>
            <cylinderGeometry args={[0.17, 0.17, 3.1, 14]} />
            <meshStandardMaterial color="#f1f5f9" metalness={0.45} roughness={0.3} />
          </mesh>
        ))}
        <RoundedBox args={[1.15, 1.15, 1.2]} radius={0.08} position={[-1.85, 0.8, 0]} castShadow>
          <meshStandardMaterial color="#0369a1" metalness={0.4} roughness={0.35} />
        </RoundedBox>
        {[-2.1, -1.4, 0.2, 1.4, 1.85].map((wx, idx) => (
          <group key={idx}>
            <mesh position={[wx, 0.25, 0.62]} rotation={[Math.PI / 2, 0, 0]}>
              <cylinderGeometry args={[0.24, 0.24, 0.14, 14]} />
              <meshStandardMaterial color="#0f172a" roughness={0.9} />
            </mesh>
            <mesh position={[wx, 0.25, -0.62]} rotation={[Math.PI / 2, 0, 0]}>
              <cylinderGeometry args={[0.24, 0.24, 0.14, 14]} />
              <meshStandardMaterial color="#0f172a" roughness={0.9} />
            </mesh>
          </group>
        ))}
      </group>

      {showLabels && (
        <Html position={[1.4, 4.25, 0.2]} center distanceFactor={19}>
          <div style={tagStyle}>
            H₂ Storage · <b>{fillPct.toFixed(1)}%</b> ({pressureBar.toFixed(0)} bar)
          </div>
        </Html>
      )}
    </group>
  );
}

/* ---------------- Mounted Live SCADA Sensor Instrumentation Network ---------------- */
function SensorProbe({ position, tag, value, status = "NORMAL", showSensors }) {
  const ringRef = useRef();
  const color =
    status === "FAULT" ? "#ef4444" : status === "WARN" ? "#f97316" : "#10b981";

  useFrame(({ clock }) => {
    if (ringRef.current) {
      const pulse = status === "NORMAL" ? 1.0 : 1.0 + Math.sin(clock.elapsedTime * 7) * 0.35;
      ringRef.current.scale.set(pulse, pulse, pulse);
    }
  });

  return (
    <group position={position}>
      <mesh castShadow>
        <cylinderGeometry args={[0.09, 0.09, 0.26, 12]} />
        <meshStandardMaterial color="#1e293b" metalness={0.8} roughness={0.25} />
      </mesh>
      <mesh ref={ringRef} position={[0, 0.2, 0]}>
        <sphereGeometry args={[0.1, 14, 14]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={2.2} />
      </mesh>
      {showSensors && (
        <Html position={[0, 0.55, 0]} center distanceFactor={19}>
          <div
            style={{
              ...sensorTagStyle,
              borderColor: color,
              color: status === "FAULT" ? "#fecaca" : status === "WARN" ? "#fed7aa" : "#e2e8f0",
            }}
          >
            {tag}: {value}
          </div>
        </Html>
      )}
    </group>
  );
}

function PlantSensorNetwork({ telemetry, showSensors }) {
  const anemoRef = useRef();
  const faultMode = telemetry?.fault_mode ?? "NONE";
  const currentA = telemetry?.stack_current_a ?? 0;
  const h2Rate = telemetry?.h2_rate_kg_hr ?? 0;
  const pressure = telemetry?.tank_pressure_bar ?? 84;
  const windKw = telemetry?.wind_kw ?? 0;

  useFrame((_, delta) => {
    if (anemoRef.current) {
      anemoRef.current.rotation.y += delta * Math.max(0.8, windKw / 110);
    }
  });

  return (
    <group>
      <group position={[-9.2, 0, -0.2]}>
        <mesh position={[0, 1.5, 0]} castShadow>
          <cylinderGeometry args={[0.04, 0.06, 3.0, 8]} />
          <meshStandardMaterial color="#94a3b8" metalness={0.7} roughness={0.3} />
        </mesh>
        <group ref={anemoRef} position={[0, 3.05, 0]}>
          <mesh>
            <boxGeometry args={[0.55, 0.04, 0.04]} />
            <meshStandardMaterial color="#334155" />
          </mesh>
          <mesh rotation={[0, Math.PI / 2, 0]}>
            <boxGeometry args={[0.55, 0.04, 0.04]} />
            <meshStandardMaterial color="#334155" />
          </mesh>
        </group>
        <SensorProbe
          position={[0, 3.25, 0]}
          tag="MET-01"
          value={faultMode === "HIGH_WIND_OOD" ? "OOD GUST" : `${windKw.toFixed(0)}kW`}
          status={faultMode === "HIGH_WIND_OOD" ? "WARN" : "NORMAL"}
          showSensors={showSensors}
        />
      </group>

      <SensorProbe
        position={[-0.35, 2.38, 1.4]}
        tag="CT-101"
        value={faultMode === "CURRENT_SENSOR_FAULT" ? "DROPOUT" : `${currentA.toFixed(0)}A`}
        status={faultMode === "CURRENT_SENSOR_FAULT" ? "FAULT" : "NORMAL"}
        showSensors={showSensors}
      />

      <SensorProbe
        position={[2.2, 3.72, 1.55]}
        tag="GD-205"
        value="0 ppm H₂"
        status="NORMAL"
        showSensors={showSensors}
      />

      <SensorProbe
        position={[5.3, 2.38, 1.4]}
        tag="FM-201"
        value={`${h2Rate.toFixed(2)}kg/h`}
        status="NORMAL"
        showSensors={showSensors}
      />

      <SensorProbe
        position={[7.8, 3.72, 0.2]}
        tag="PT-301"
        value={`${pressure.toFixed(0)} bar`}
        status={pressure > 330 ? "WARN" : "NORMAL"}
        showSensors={showSensors}
      />
    </group>
  );
}

/* ---------------- Multi-Pulse Visible Process Flow Pipelines ---------------- */
function IndustrialPipe({ start, end, flowColor, flowSpeed = 1, active = true, pulseCount = 4 }) {
  const pulsesRef = useRef();
  const { mid, length, quat, startVec, endVec } = useMemo(() => {
    const s = new THREE.Vector3(...start);
    const e = new THREE.Vector3(...end);
    const dir = new THREE.Vector3().subVectors(e, s);
    const len = dir.length();
    const m = new THREE.Vector3().addVectors(s, e).multiplyScalar(0.5);
    const q = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      dir.clone().normalize()
    );
    return { mid: m, length: len, quat: q, startVec: s, endVec: e };
  }, [start, end]);

  const progress = useRef(0);

  useFrame((_, delta) => {
    if (!pulsesRef.current || !active) return;
    progress.current = (progress.current + delta * Math.max(0.35, flowSpeed * 0.7)) % 1;
    pulsesRef.current.children.forEach((bead, i) => {
      const t = (progress.current + i / pulseCount) % 1;
      bead.position.lerpVectors(startVec, endVec, t);
    });
  });

  return (
    <group>
      <mesh position={mid} quaternion={quat} castShadow>
        <cylinderGeometry args={[0.08, 0.08, length, 12]} />
        <meshStandardMaterial
          color={active ? flowColor : "#64748b"}
          metalness={0.55}
          roughness={0.35}
          transparent
          opacity={0.75}
        />
      </mesh>
      {active && (
        <group ref={pulsesRef}>
          {Array.from({ length: pulseCount }, (_, i) => (
            <mesh key={i} position={start}>
              <sphereGeometry args={[0.145, 12, 12]} />
              <meshStandardMaterial color={flowColor} emissive={flowColor} emissiveIntensity={2.4} />
            </mesh>
          ))}
        </group>
      )}
    </group>
  );
}

/* ---------------- Main Exported 3D Plant Scene ---------------- */
export default function PlantScene3D({ telemetry, showLabels = true, onSelectUnit = () => {} }) {
  const [camPreset, setCamPreset] = useState("OVERVIEW");
  const [forceDaylight, setForceDaylight] = useState(false);
  const [showSensors, setShowSensors] = useState(true);
  const [enclosedRoof, setEnclosedRoof] = useState(false);
  const controlsRef = useRef();

  const windKw = telemetry?.wind_kw ?? 0;
  const solarKw = telemetry?.solar_kw ?? 0;
  const socPct = telemetry?.bess_soc_pct ?? 50;
  const bessKw = telemetry?.bess_power_kw ?? 0;
  const stackKw = telemetry?.stack_power_kw ?? 0;
  const h2Rate = telemetry?.h2_rate_kg_hr ?? 0;
  const mode = telemetry?.operating_mode ?? "HOT_STANDBY";
  const tankFill = telemetry?.tank_fill_pct ?? 24;
  const pressure = telemetry?.tank_pressure_bar ?? 84;

  // Accurate Day / Golden Hour / Night Sky Cycle (Fixes 18:45 black-sky bug)
  let hour = 12;
  if (telemetry?.timestamp) {
    const parts = telemetry.timestamp.slice(11, 16).split(":");
    hour = Number(parts[0]) + Number(parts[1] || 0) / 60;
  }
  const isClockNight = hour < 6 || hour >= 19;
  const isNight = forceDaylight ? false : isClockNight;
  const effectiveHour = forceDaylight ? 12.5 : hour;
  const isGoldenHour = !isNight && (effectiveHour < 7.5 || effectiveHour > 17.2);

  // Clamp normalized daylight progress strictly inside [0.08, 0.92] so sun stays cleanly above horizon during daylight
  const dayT = Math.min(0.92, Math.max(0.08, (effectiveHour - 6) / 13));
  const sunAngle = dayT * Math.PI;
  const sunPos = [
    -Math.cos(sunAngle) * 34,
    Math.max(4.5, Math.sin(sunAngle) * 26),
    -30,
  ];
  const sunVisualPos = [
    -Math.cos(sunAngle) * 26,
    Math.max(6.5, Math.sin(sunAngle) * 18),
    -38,
  ];

  const fogColor = isNight ? "#0b1422" : isGoldenHour ? "#f6d5b8" : "#c5e3f8";

  return (
    <div style={{ position: "relative", width: "100%", height: "100%" }}>
      {/* Camera Preset + Architecture & Sensor Toolbar */}
      <div
        style={{
          position: "absolute",
          top: 12,
          left: 12,
          zIndex: 10,
          display: "flex",
          flexWrap: "wrap",
          gap: 5,
          background: "rgba(255,255,255,0.9)",
          backdropFilter: "blur(6px)",
          padding: 4,
          borderRadius: 10,
          border: "1px solid #cbd5e1",
        }}
      >
        {[
          ["OVERVIEW", "Overview"],
          ["RENEWABLES", "Wind & Solar"],
          ["PEM", "PEM Hall"],
          ["STORAGE", "H₂ Storage"],
          ["SITE_MAP", "Site Map"],
        ].map(([key, label]) => (
          <button
            key={key}
            onClick={() => setCamPreset(key)}
            style={{
              padding: "4px 9px",
              borderRadius: 7,
              border: "none",
              fontSize: 11,
              fontWeight: 600,
              cursor: "pointer",
              background: camPreset === key ? "#0284c7" : "transparent",
              color: camPreset === key ? "#ffffff" : "#334155",
            }}
          >
            {label}
          </button>
        ))}

        <div style={{ width: 1, background: "#cbd5e1", margin: "2px 2px" }} />

        <button
          onClick={() => setShowSensors((v) => !v)}
          style={{
            padding: "4px 9px",
            borderRadius: 7,
            border: "none",
            fontSize: 11,
            fontWeight: 600,
            cursor: "pointer",
            background: showSensors ? "#0f172a" : "#f1f5f9",
            color: showSensors ? "#38bdf8" : "#475569",
          }}
        >
          Sensors {showSensors ? "ON" : "OFF"}
        </button>

        <button
          onClick={() => setEnclosedRoof((v) => !v)}
          style={{
            padding: "4px 9px",
            borderRadius: 7,
            border: "none",
            fontSize: 11,
            fontWeight: 600,
            cursor: "pointer",
            background: enclosedRoof ? "#334155" : "#f1f5f9",
            color: enclosedRoof ? "#f8fafc" : "#475569",
          }}
        >
          {enclosedRoof ? "Hall: Enclosed" : "Hall: Cutaway"}
        </button>
      </div>

      {/* Day / Golden Hour / Night Toggle */}
      <button
        onClick={() => setForceDaylight((v) => !v)}
        title="Click to lock bright midday lighting"
        style={{
          position: "absolute",
          top: 12,
          right: 12,
          zIndex: 10,
          padding: "4px 10px",
          borderRadius: 8,
          fontSize: 11,
          fontWeight: 600,
          cursor: "pointer",
          background: isNight
            ? "rgba(15,23,42,0.84)"
            : isGoldenHour
            ? "rgba(255,247,237,0.94)"
            : "rgba(255,255,255,0.92)",
          color: isNight ? "#fef08a" : isGoldenHour ? "#c2410c" : "#0f172a",
          border: "1px solid rgba(148,163,184,0.45)",
        }}
      >
        {forceDaylight
          ? "☀ Midday Locked"
          : isNight
          ? "☾ Night Shift"
          : isGoldenHour
          ? "🌅 Golden Hour"
          : "☀ Daylight"}{" "}
        · {telemetry?.timestamp?.slice(11, 16) ?? "12:00"}
      </button>

      {/* Process Flow Pipeline Legend */}
      <div
        style={{
          position: "absolute",
          bottom: 12,
          right: 12,
          zIndex: 10,
          display: "flex",
          gap: 10,
          flexWrap: "wrap",
          padding: "5px 10px",
          borderRadius: 9,
          fontSize: 10.5,
          fontWeight: 600,
          background: "rgba(255,255,255,0.9)",
          backdropFilter: "blur(6px)",
          border: "1px solid #cbd5e1",
          color: "#334155",
        }}
      >
        <span><b style={{ color: "#0284c7" }}>●</b> Wind AC</span>
        <span><b style={{ color: "#f59e0b" }}>●</b> Solar DC</span>
        <span><b style={{ color: "#22c55e" }}>●</b> DC Bus → PEM</span>
        <span><b style={{ color: "#60a5fa" }}>●</b> DI Water</span>
        <span><b style={{ color: "#0ea5e9" }}>●</b> Green H₂</span>
      </div>

      <Canvas
        shadows
        dpr={[1, 1.5]}
        camera={{ position: [0.5, 9.2, 20.5], fov: 40 }}
        style={{ width: "100%", height: "100%" }}
      >
        {isNight ? (
          <>
            <color attach="background" args={["#0b1422"]} />
            <fog attach="fog" args={["#0b1422", 45, 115]} />
            <Stars radius={70} depth={30} count={1600} factor={3.2} fade />
          </>
        ) : (
          <>
            <color attach="background" args={[isGoldenHour ? "#f6c9a4" : "#87cefa"]} />
            <Sky
              sunPosition={sunPos}
              turbidity={isGoldenHour ? 7.5 : 2.2}
              rayleigh={isGoldenHour ? 2.4 : 0.9}
              mieCoefficient={0.005}
              mieDirectionalG={0.8}
            />
            <fog attach="fog" args={[fogColor, 75, 175]} />
          </>
        )}

        <Environment preset={isNight ? "night" : "park"} />
        <hemisphereLight
          args={[
            isNight ? "#1e3a5f" : isGoldenHour ? "#fed7aa" : "#bae6fd",
            isNight ? "#0f172a" : "#6ea862",
            isNight ? 0.35 : 0.7,
          ]}
        />
        <directionalLight
          position={isNight ? [8, 14, 10] : sunPos}
          color={isGoldenHour ? "#fed7aa" : "#ffffff"}
          intensity={isNight ? 0.38 : 1.45}
          castShadow
          shadow-mapSize={[1024, 1024]}
          shadow-camera-left={-20}
          shadow-camera-right={20}
          shadow-camera-top={16}
          shadow-camera-bottom={-16}
        />

        <AtmosphereAndWind
          isNight={isNight}
          isGoldenHour={isGoldenHour}
          sunVisualPos={sunVisualPos}
          windKw={windKw}
        />
        <RealisticLandscape isNight={isNight} windKw={windKw} />
        <IndustrialCompound isNight={isNight} />
        <ContactShadows position={[0, 0.08, 0]} opacity={0.28} scale={36} blur={2.0} far={9} />

        {/* Wind Corridor Turbines */}
        <WindTurbine position={[-11.5, 0, -4.5]} windKw={windKw} showLabels={showLabels} onSelect={onSelectUnit} />
        <WindTurbine position={[-17.8, 0, -11.5]} windKw={windKw} showLabels={false} onSelect={onSelectUnit} scale={0.85} isSecondary />
        <WindTurbine position={[-22.5, 0.4, -21.0]} windKw={windKw} showLabels={false} onSelect={onSelectUnit} scale={0.72} isSecondary />

        {/* Enclosed Industrial Plant Units */}
        <SolarFarm position={[-6.8, 0, 2.2]} solarKw={solarKw} showLabels={showLabels} onSelect={onSelectUnit} />
        <BESSContainer position={[-2.8, 0.06, -1.4]} socPct={socPct} bessKw={bessKw} showLabels={showLabels} onSelect={onSelectUnit} />
        <PEMElectrolyzerHall
          position={[2.2, 0.06, -0.4]}
          mode={mode}
          stackKw={stackKw}
          h2Rate={h2Rate}
          showLabels={showLabels}
          enclosedRoof={enclosedRoof}
          onSelect={onSelectUnit}
        />
        <HydrogenStorageBay
          position={[7.8, 0.06, -1.0]}
          fillPct={tankFill}
          pressureBar={pressure}
          h2Rate={h2Rate}
          showLabels={showLabels}
          onSelect={onSelectUnit}
        />

        {/* Mounted SCADA Sensors */}
        <PlantSensorNetwork telemetry={telemetry} showSensors={showSensors} />

        {/* Visible Front & Overhead Multi-Pulse Energy, Water & H2 Pipelines */}
        <IndustrialPipe start={[-11.5, 0.4, -4.5]} end={[-4.2, 0.4, -1.5]} flowColor="#0284c7" flowSpeed={windKw / 450} active={windKw > 20} pulseCount={5} />
        <IndustrialPipe start={[-4.9, 0.4, 1.5]} end={[-4.2, 0.4, -0.9]} flowColor="#f59e0b" flowSpeed={solarKw / 350} active={solarKw > 20} pulseCount={4} />
        <IndustrialPipe start={[-1.3, 2.2, 1.4]} end={[0.1, 2.2, 1.4]} flowColor="#22c55e" flowSpeed={stackKw / 420} active={stackKw > 50} pulseCount={4} />
        <IndustrialPipe start={[2.2, 0.45, -4.8]} end={[2.2, 0.45, -2.35]} flowColor="#60a5fa" flowSpeed={1.1} active={h2Rate > 0.2} pulseCount={4} />
        <IndustrialPipe start={[4.45, 2.2, 1.4]} end={[6.4, 2.2, 1.4]} flowColor="#0ea5e9" flowSpeed={h2Rate / 8} active={h2Rate > 0.2} pulseCount={4} />
        <IndustrialPipe start={[7.8, 1.2, 0.4]} end={[7.8, 1.2, 3.3]} flowColor="#38bdf8" flowSpeed={h2Rate / 10} active={h2Rate > 0.2} pulseCount={3} />

        <OrbitControls
          ref={controlsRef}
          enableDamping
          dampingFactor={0.08}
          maxPolarAngle={Math.PI / 2.12}
          minDistance={5.0}
          maxDistance={34}
        />
        <CameraRig preset={camPreset} controlsRef={controlsRef} />
      </Canvas>
    </div>
  );
}
