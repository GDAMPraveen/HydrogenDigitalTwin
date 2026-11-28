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
  OVERVIEW: { pos: [0.5, 8.2, 16.5], target: [0, 1.2, 0] },
  RENEWABLES: { pos: [-9.5, 5.2, 8.5], target: [-6.0, 2.2, 0.5] },
  PEM: { pos: [2.2, 3.6, 6.2], target: [2.0, 1.2, 0] },
  STORAGE: { pos: [9.5, 4.4, 7.2], target: [6.8, 1.5, 0.5] },
};

function CameraRig({ preset, controlsRef }) {
  const { camera } = useThree();
  const isTransitioning = useRef(false);
  const lastPreset = useRef(preset);

  if (lastPreset.current !== preset) {
    lastPreset.current = preset;
    isTransitioning.current = true;
  }

  useFrame(() => {
    if (!isTransitioning.current || !controlsRef.current) return;
    const cfg = CAMERA_PRESETS[preset] || CAMERA_PRESETS.OVERVIEW;
    const targetPos = new THREE.Vector3(...cfg.pos);
    const targetLook = new THREE.Vector3(...cfg.target);

    camera.position.lerp(targetPos, 0.08);
    controlsRef.current.target.lerp(targetLook, 0.08);
    controlsRef.current.update();

    if (camera.position.distanceTo(targetPos) < 0.08) {
      isTransitioning.current = false;
    }
  });

  return null;
}

/* ---------------- Nature & Terrain ---------------- */
function NatureEnvironment({ isNight }) {
  const trees = useMemo(
    () => [
      [-14, -7], [-12.5, -9], [-9.5, -10], [-4, -11], [2, -10.5], [8, -11],
      [13, -8], [15, -5], [14.5, 4], [13.5, 8], [-14.5, 5], [-13, 8.5],
      [-8, 9.5], [10.5, 9.5],
    ],
    []
  );

  const hills = useMemo(
    () => [
      { pos: [-22, -2, -26], scale: [18, 9, 14], color: isNight ? "#1e3a2f" : "#7da87b" },
      { pos: [4, -2, -30], scale: [24, 11, 16], color: isNight ? "#1b332a" : "#6f9c73" },
      { pos: [26, -2, -24], scale: [18, 8, 14], color: isNight ? "#1e3a2f" : "#84b082" },
      { pos: [-28, -2, -8], scale: [14, 7, 16], color: isNight ? "#1b332a" : "#79a478" },
    ],
    [isNight]
  );

  return (
    <group>
      {/* Grass Terrain */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.04, 0]} receiveShadow>
        <planeGeometry args={[120, 120]} />
        <meshStandardMaterial color={isNight ? "#1f3326" : "#8fb986"} roughness={0.95} />
      </mesh>

      {/* Rolling Distant Hills */}
      {hills.map((h, i) => (
        <mesh key={i} position={h.pos} scale={h.scale}>
          <dodecahedronGeometry args={[1, 1]} />
          <meshStandardMaterial color={h.color} roughness={0.95} flatShading />
        </mesh>
      ))}

      {/* Perimeter Pine Trees */}
      {trees.map(([x, z], idx) => (
        <group key={idx} position={[x, 0, z]}>
          <mesh position={[0, 0.45, 0]} castShadow>
            <cylinderGeometry args={[0.1, 0.14, 0.9, 8]} />
            <meshStandardMaterial color="#6b4f3a" roughness={0.9} />
          </mesh>
          <mesh position={[0, 1.35, 0]} castShadow>
            <coneGeometry args={[0.68, 1.5, 8]} />
            <meshStandardMaterial color={isNight ? "#1c4532" : "#3b7a57"} roughness={0.9} />
          </mesh>
          <mesh position={[0, 2.1, 0]} castShadow>
            <coneGeometry args={[0.5, 1.2, 8]} />
            <meshStandardMaterial color={isNight ? "#22543d" : "#4a8c66"} roughness={0.9} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

/* ---------------- Industrial Facility Compound ---------------- */
function IndustrialCompound({ isNight }) {
  return (
    <group>
      {/* Concrete / Gravel Plant Yard */}
      <mesh position={[0, 0.01, 0.2]} receiveShadow>
        <boxGeometry args={[21.5, 0.06, 12.6]} />
        <meshStandardMaterial color={isNight ? "#475569" : "#d6dde3"} roughness={0.92} />
      </mesh>

      {/* Asphalt Access Road */}
      <mesh position={[0, 0.02, 5.2]} receiveShadow>
        <boxGeometry args={[21.2, 0.05, 1.9]} />
        <meshStandardMaterial color="#334155" roughness={0.9} />
      </mesh>
      {/* Road Center Dashes */}
      {[-8, -4, 0, 4, 8].map((x) => (
        <mesh key={x} position={[x, 0.05, 5.2]}>
          <boxGeometry args={[1.4, 0.01, 0.1]} />
          <meshStandardMaterial color="#e2e8f0" />
        </mesh>
      ))}

      {/* Perimeter Fence Posts */}
      {[-10.5, -5.2, 0, 5.2, 10.5].map((x) => (
        <group key={x}>
          <mesh position={[x, 0.55, -6.0]}>
            <cylinderGeometry args={[0.04, 0.04, 1.1, 8]} />
            <meshStandardMaterial color="#64748b" metalness={0.6} />
          </mesh>
          <mesh position={[x, 0.55, 6.4]}>
            <cylinderGeometry args={[0.04, 0.04, 1.1, 8]} />
            <meshStandardMaterial color="#64748b" metalness={0.6} />
          </mesh>
        </group>
      ))}
      {/* Fence Rails */}
      <mesh position={[0, 0.85, -6.0]}>
        <boxGeometry args={[21.0, 0.04, 0.04]} />
        <meshStandardMaterial color="#94a3b8" metalness={0.6} />
      </mesh>

      {/* SCADA Control Room Building */}
      <group position={[-1.8, 0, -4.1]}>
        <RoundedBox args={[3.4, 1.8, 2.2]} radius={0.05} position={[0, 0.92, 0]} castShadow>
          <meshStandardMaterial color="#e2e8f0" roughness={0.6} />
        </RoundedBox>
        {/* Roof Trim */}
        <mesh position={[0, 1.86, 0]}>
          <boxGeometry args={[3.55, 0.12, 2.35]} />
          <meshStandardMaterial color="#475569" />
        </mesh>
        {/* Glowing Control Room Windows */}
        {[-0.9, 0, 0.9].map((wx) => (
          <mesh key={wx} position={[wx, 1.05, 1.11]}>
            <boxGeometry args={[0.62, 0.52, 0.03]} />
            <meshStandardMaterial
              color={isNight ? "#fef08a" : "#38bdf8"}
              emissive={isNight ? "#facc15" : "#0ea5e9"}
              emissiveIntensity={isNight ? 1.4 : 0.25}
            />
          </mesh>
        ))}
        {/* Comms Mast */}
        <mesh position={[1.2, 2.4, -0.4]}>
          <cylinderGeometry args={[0.03, 0.05, 1.1, 8]} />
          <meshStandardMaterial color="#94a3b8" />
        </mesh>
      </group>

      {/* Deionized Water Treatment Tank (Feeds PEM Stack) */}
      <group position={[2.2, 0, -3.7]}>
        <mesh position={[0, 1.0, 0]} castShadow>
          <cylinderGeometry args={[0.75, 0.75, 1.9, 24]} />
          <meshStandardMaterial color="#bae6fd" metalness={0.35} roughness={0.3} />
        </mesh>
        <mesh position={[0, 1.96, 0]}>
          <cylinderGeometry args={[0.78, 0.78, 0.12, 24]} />
          <meshStandardMaterial color="#64748b" metalness={0.6} />
        </mesh>
      </group>

      {/* H2 Tube-Trailer Transport Truck (Offtake Bay) */}
      <group position={[7.4, 0, 4.9]}>
        {/* Trailer Chassis */}
        <mesh position={[0, 0.45, 0]} castShadow>
          <boxGeometry args={[3.4, 0.25, 1.15]} />
          <meshStandardMaterial color="#334155" />
        </mesh>
        {/* High-Pressure H2 Tubes */}
        {[-0.32, 0, 0.32].map((z) => (
          <mesh key={z} position={[0, 0.85, z]} rotation={[0, 0, Math.PI / 2]} castShadow>
            <cylinderGeometry args={[0.16, 0.16, 3.1, 16]} />
            <meshStandardMaterial color="#e2e8f0" metalness={0.65} roughness={0.25} />
          </mesh>
        ))}
        {/* Cab */}
        <RoundedBox args={[1.05, 1.1, 1.12]} radius={0.08} position={[-2.15, 0.78, 0]} castShadow>
          <meshStandardMaterial color="#0284c7" roughness={0.4} />
        </RoundedBox>
        {/* Wheels */}
        {[-2.2, -1.1, 0.9, 1.4].map((wx) => (
          <group key={wx}>
            <mesh position={[wx, 0.22, 0.6]} rotation={[Math.PI / 2, 0, 0]}>
              <cylinderGeometry args={[0.22, 0.22, 0.14, 14]} />
              <meshStandardMaterial color="#0f172a" />
            </mesh>
            <mesh position={[wx, 0.22, -0.6]} rotation={[Math.PI / 2, 0, 0]}>
              <cylinderGeometry args={[0.22, 0.22, 0.14, 14]} />
              <meshStandardMaterial color="#0f172a" />
            </mesh>
          </group>
        ))}
      </group>

      {/* Nighttime Yard Floodlights */}
      {isNight && (
        <>
          <pointLight position={[-1.8, 3.5, -2.5]} intensity={14} distance={14} color="#fef3c7" />
          <pointLight position={[2.2, 3.5, 0.8]} intensity={16} distance={14} color="#e0f2fe" />
          <pointLight position={[6.5, 3.8, 1.0]} intensity={14} distance={14} color="#bae6fd" />
        </>
      )}
    </group>
  );
}

/* ---------------- Core Plant Subsystems ---------------- */
function FoundationPad({ position, size = [3, 0.16, 3] }) {
  return (
    <mesh position={[position[0], size[1] / 2 + 0.03, position[2]]} receiveShadow>
      <boxGeometry args={size} />
      <meshStandardMaterial color="#94a3b8" roughness={0.85} metalness={0.08} />
    </mesh>
  );
}

function FlowParticles({ start, end, color, speed = 1, active = true, count = 6 }) {
  const refs = useRef([]);
  const startVec = useMemo(() => new THREE.Vector3(...start), [start]);
  const endVec = useMemo(() => new THREE.Vector3(...end), [end]);

  useFrame((state) => {
    if (!active) return;
    const tBase = state.clock.elapsedTime * Math.max(0.25, speed);
    refs.current.forEach((mesh, i) => {
      if (!mesh) return;
      const t = (tBase + i / count) % 1;
      mesh.position.lerpVectors(startVec, endVec, t);
    });
  });

  if (!active) return null;

  return (
    <group>
      {Array.from({ length: count }).map((_, i) => (
        <mesh key={i} ref={(el) => (refs.current[i] = el)}>
          <sphereGeometry args={[0.085, 12, 12]} />
          <meshStandardMaterial color={color} emissive={color} emissiveIntensity={1.9} />
        </mesh>
      ))}
    </group>
  );
}

function IndustrialPipe({ start, end, color = "#475569", flowColor = "#38bdf8", flowSpeed = 1, active = true }) {
  const s = new THREE.Vector3(...start);
  const e = new THREE.Vector3(...end);
  const mid = s.clone().add(e).multiplyScalar(0.5);
  const len = s.distanceTo(e);
  const dir = e.clone().sub(s).normalize();
  const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);

  return (
    <group>
      <mesh position={mid} quaternion={quat} castShadow>
        <cylinderGeometry args={[0.065, 0.065, len, 14]} />
        <meshStandardMaterial color={color} metalness={0.65} roughness={0.3} />
      </mesh>
      <FlowParticles start={start} end={end} color={flowColor} speed={flowSpeed} active={active} />
    </group>
  );
}

function WindTurbine({ position, windKw, showLabels, onSelect, scale = 1, isSecondary = false }) {
  const rotorRef = useRef();
  useFrame((_, delta) => {
    if (rotorRef.current) {
      const omega = 0.35 + (windKw / 1200) * 4.2;
      rotorRef.current.rotation.z -= delta * omega;
    }
  });

  return (
    <group
      position={position}
      scale={scale}
      onClick={(e) => {
        if (!isSecondary) {
          e.stopPropagation();
          onSelect("WIND");
        }
      }}
    >
      <FoundationPad position={[0, 0, 0]} size={[1.8, 0.2, 1.8]} />
      <mesh position={[0, 3.0, 0]} castShadow>
        <cylinderGeometry args={[0.11, 0.28, 5.8, 24]} />
        <meshStandardMaterial color="#f8fafc" metalness={0.35} roughness={0.3} />
      </mesh>
      <RoundedBox args={[0.52, 0.48, 1.15]} radius={0.08} position={[0, 5.95, 0.1]} castShadow>
        <meshStandardMaterial color="#cbd5e1" metalness={0.45} roughness={0.3} />
      </RoundedBox>
      <group ref={rotorRef} position={[0, 5.95, 0.72]}>
        <mesh rotation={[Math.PI / 2, 0, 0]} castShadow>
          <coneGeometry args={[0.2, 0.45, 20]} />
          <meshStandardMaterial color="#94a3b8" metalness={0.5} roughness={0.25} />
        </mesh>
        {[0, 120, 240].map((deg) => (
          <group key={deg} rotation={[0, 0, (deg * Math.PI) / 180]}>
            <mesh position={[0, 1.25, 0]} rotation={[0, 0.2, 0]} castShadow>
              <boxGeometry args={[0.16, 2.35, 0.04]} />
              <meshStandardMaterial color="#f1f5f9" metalness={0.25} roughness={0.25} />
            </mesh>
          </group>
        ))}
      </group>
      {showLabels && !isSecondary && (
        <Html position={[0, 6.85, 0]} center distanceFactor={16}>
          <div style={tagStyle}>Wind · <b>{windKw.toFixed(0)} kW</b></div>
        </Html>
      )}
    </group>
  );
}

function SolarFarm({ position, solarKw, showLabels, onSelect }) {
  const glow = Math.min(1, solarKw / 800);
  return (
    <group position={position} onClick={(e) => { e.stopPropagation(); onSelect("SOLAR"); }}>
      <FoundationPad position={[0, 0, 0]} size={[4.2, 0.12, 2.5]} />
      {[-1.3, 0, 1.3].map((x) => (
        <group key={x} position={[x, 0.75, 0]}>
          <mesh position={[0, -0.35, -0.25]} castShadow>
            <cylinderGeometry args={[0.045, 0.055, 0.75, 10]} />
            <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.3} />
          </mesh>
          <mesh rotation={[-0.48, 0, 0]} castShadow>
            <boxGeometry args={[1.15, 0.06, 1.65]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.8} roughness={0.25} />
          </mesh>
          <mesh position={[0, 0.035, 0]} rotation={[-0.48, 0, 0]}>
            <boxGeometry args={[1.07, 0.02, 1.57]} />
            <meshStandardMaterial
              color="#0c4a6e"
              emissive="#38bdf8"
              emissiveIntensity={0.1 + glow * 0.55}
              metalness={0.75}
              roughness={0.15}
            />
          </mesh>
        </group>
      ))}
      {showLabels && (
        <Html position={[0, 0.3, 1.75]} center distanceFactor={16}>
          <div style={tagStyle}>Solar PV · <b>{solarKw.toFixed(0)} kW</b></div>
        </Html>
      )}
    </group>
  );
}

function BESSContainer({ position, socPct, bessKw, showLabels, onSelect }) {
  const barHeight = Math.max(0.08, (socPct / 100) * 1.35);
  return (
    <group position={position} onClick={(e) => { e.stopPropagation(); onSelect("BESS"); }}>
      <FoundationPad position={[0, 0, 0]} size={[2.8, 0.16, 1.9]} />
      <RoundedBox args={[2.3, 1.75, 1.35]} radius={0.05} position={[0, 1.05, 0]} castShadow>
        <meshStandardMaterial color="#e2e8f0" metalness={0.45} roughness={0.38} />
      </RoundedBox>
      <mesh position={[0.55, 2.08, 0]} castShadow>
        <boxGeometry args={[0.85, 0.32, 0.9]} />
        <meshStandardMaterial color="#64748b" metalness={0.6} roughness={0.35} />
      </mesh>
      <mesh position={[-0.95, 1.05, 0.69]}>
        <boxGeometry args={[0.18, 1.4, 0.04]} />
        <meshStandardMaterial color="#1e293b" />
      </mesh>
      <mesh position={[-0.95, 0.37 + barHeight / 2, 0.71]}>
        <boxGeometry args={[0.12, barHeight, 0.03]} />
        <meshStandardMaterial color="#22c55e" emissive="#22c55e" emissiveIntensity={1.0} />
      </mesh>
      {showLabels && (
        <Html position={[0, 2.6, 0]} center distanceFactor={16}>
          <div style={tagStyle}>BESS · <b>{socPct.toFixed(1)}%</b> ({bessKw >= 0 ? "+" : ""}{bessKw.toFixed(0)} kW)</div>
        </Html>
      )}
    </group>
  );
}

function PEMElectrolyzerSkid({ position, mode, stackKw, h2Rate, showLabels, onSelect }) {
  const statusColor =
    mode === "FAULT_FALLBACK"
      ? "#ef4444"
      : mode === "WARNING_OOD"
      ? "#f97316"
      : mode === "HOT_STANDBY"
      ? "#94a3b8"
      : "#10b981";

  return (
    <group position={position} onClick={(e) => { e.stopPropagation(); onSelect("PEM"); }}>
      <FoundationPad position={[0, 0, 0]} size={[3.6, 0.18, 2.4]} />
      <mesh position={[0, 0.3, 0]} castShadow>
        <boxGeometry args={[3.2, 0.2, 2.0]} />
        <meshStandardMaterial color="#334155" metalness={0.75} roughness={0.35} />
      </mesh>
      <group position={[-0.45, 1.08, 0]}>
        <mesh position={[-0.75, 0, 0]} castShadow>
          <boxGeometry args={[0.16, 1.3, 1.1]} />
          <meshStandardMaterial color="#1e293b" metalness={0.8} roughness={0.3} />
        </mesh>
        <mesh position={[0.75, 0, 0]} castShadow>
          <boxGeometry args={[0.16, 1.3, 1.1]} />
          <meshStandardMaterial color="#1e293b" metalness={0.8} roughness={0.3} />
        </mesh>
        {[-0.5, -0.25, 0, 0.25, 0.5].map((x) => (
          <mesh key={x} position={[x, 0, 0]} castShadow>
            <boxGeometry args={[0.18, 1.15, 0.96]} />
            <meshStandardMaterial
              color="#e2e8f0"
              emissive={statusColor}
              emissiveIntensity={mode === "FAULT_FALLBACK" ? 0.75 : 0.28}
              metalness={0.65}
              roughness={0.25}
            />
          </mesh>
        ))}
      </group>
      {[0.85, 1.25].map((x, idx) => (
        <group key={x} position={[x, 1.18, idx === 0 ? -0.35 : 0.35]}>
          <mesh castShadow>
            <cylinderGeometry args={[0.2, 0.2, 1.4, 20]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.8} roughness={0.2} />
          </mesh>
          <mesh position={[0, 0.7, 0]}>
            <sphereGeometry args={[0.2, 20, 12]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.8} roughness={0.2} />
          </mesh>
        </group>
      ))}
      <mesh position={[-1.35, 2.08, 0.75]}>
        <sphereGeometry args={[0.14, 16, 16]} />
        <meshStandardMaterial color={statusColor} emissive={statusColor} emissiveIntensity={2.0} />
      </mesh>
      {showLabels && (
        <Html position={[0, 2.7, 0]} center distanceFactor={16}>
          <div style={{ ...tagStyle, borderLeft: `4px solid ${statusColor}` }}>
            PEM Stack · <b>{mode}</b><br />
            {stackKw.toFixed(0)} kW · {h2Rate.toFixed(2)} kg/hr
          </div>
        </Html>
      )}
    </group>
  );
}

function HydrogenStorageFarm({ position, fillPct, pressureBar, showLabels, onSelect }) {
  const fillH = Math.max(0.1, (fillPct / 100) * 2.4);
  return (
    <group position={position} onClick={(e) => { e.stopPropagation(); onSelect("STORAGE"); }}>
      <FoundationPad position={[0, 0, 0]} size={[2.8, 0.18, 2.8]} />
      {[-0.65, 0.65].map((z) => (
        <group key={z} position={[0, 0, z]}>
          <mesh position={[0, 1.68, 0]} castShadow>
            <cylinderGeometry args={[0.52, 0.52, 2.5, 28]} />
            <meshStandardMaterial color="#e2e8f0" metalness={0.4} roughness={0.15} transparent opacity={0.42} />
          </mesh>
          <mesh position={[0, 2.93, 0]} castShadow>
            <sphereGeometry args={[0.52, 28, 16]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.75} roughness={0.25} />
          </mesh>
          <mesh position={[0, 0.43, 0]}>
            <sphereGeometry args={[0.52, 28, 16]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.75} roughness={0.25} />
          </mesh>
          <mesh position={[0, 0.48 + fillH / 2, 0]}>
            <cylinderGeometry args={[0.44, 0.44, fillH, 24]} />
            <meshStandardMaterial color="#38bdf8" emissive="#0ea5e9" emissiveIntensity={0.55} />
          </mesh>
        </group>
      ))}
      {showLabels && (
        <Html position={[0, 3.85, 0]} center distanceFactor={16}>
          <div style={tagStyle}>
            H₂ Storage · <b>{fillPct.toFixed(1)}%</b> ({pressureBar.toFixed(0)} bar)
          </div>
        </Html>
      )}
    </group>
  );
}

const tagStyle = {
  background: "rgba(255, 255, 255, 0.94)",
  backdropFilter: "blur(6px)",
  padding: "4px 9px",
  borderRadius: "8px",
  border: "1px solid #cbd5e1",
  fontSize: "11px",
  color: "#0f172a",
  whiteSpace: "nowrap",
  boxShadow: "0 4px 12px rgba(15, 23, 42, 0.12)",
  pointerEvents: "none",
};

export default function PlantScene3D({ telemetry, showLabels = true, onSelectUnit = () => {} }) {
  const [camPreset, setCamPreset] = useState("OVERVIEW");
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

  // Sync Sky & Lighting to Live Plant Clock
  let hour = 12;
  if (telemetry?.timestamp) {
    const parts = telemetry.timestamp.slice(11, 16).split(":");
    hour = Number(parts[0]) + Number(parts[1] || 0) / 60;
  }
  const isNight = hour < 6 || hour >= 19;
  const sunAngle = ((hour - 6) / 12) * Math.PI;
  const sunPos = [
    Math.cos(sunAngle) * 35,
    Math.max(-6, Math.sin(sunAngle) * 28),
    -18,
  ];

  return (
    <div style={{ position: "relative", width: "100%", height: "100%" }}>
      {/* Camera Preset Switcher */}
      <div
        style={{
          position: "absolute",
          top: 12,
          left: 12,
          zIndex: 10,
          display: "flex",
          gap: 6,
          background: "rgba(255,255,255,0.88)",
          backdropFilter: "blur(6px)",
          padding: 4,
          borderRadius: 10,
          border: "1px solid #cbd5e1",
        }}
      >
        {[
          ["OVERVIEW", "Overview"],
          ["RENEWABLES", "Wind & Solar"],
          ["PEM", "PEM Stack"],
          ["STORAGE", "H₂ Storage"],
        ].map(([key, label]) => (
          <button
            key={key}
            onClick={() => setCamPreset(key)}
            style={{
              padding: "4px 10px",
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
      </div>

      {/* Day / Night Indicator Badge */}
      <div
        style={{
          position: "absolute",
          top: 12,
          right: 12,
          zIndex: 10,
          padding: "4px 10px",
          borderRadius: 8,
          fontSize: 11,
          fontWeight: 600,
          background: isNight ? "rgba(15,23,42,0.82)" : "rgba(255,255,255,0.88)",
          color: isNight ? "#fef08a" : "#0f172a",
          border: "1px solid rgba(148,163,184,0.4)",
        }}
      >
        {isNight ? "☾ Night Shift" : "☀ Daylight"} · {telemetry?.timestamp?.slice(11, 16) ?? "12:00"}
      </div>

      <Canvas shadows camera={{ position: [0.5, 8.2, 16.5], fov: 40 }} style={{ width: "100%", height: "100%" }}>
        {isNight ? (
          <>
            <color attach="background" args={["#0f172a"]} />
            <fog attach="fog" args={["#0f172a", 26, 65]} />
            <Stars radius={60} depth={30} count={1600} factor={3} fade />
          </>
        ) : (
          <>
            <Sky sunPosition={sunPos} turbidity={4} rayleigh={1.2} />
            <fog attach="fog" args={["#cfe5f5", 32, 75]} />
          </>
        )}

        <Environment preset={isNight ? "night" : "park"} />
        <ambientLight intensity={isNight ? 0.28 : 0.55} />
        <directionalLight
          position={isNight ? [8, 14, 10] : sunPos}
          intensity={isNight ? 0.35 : 1.4}
          castShadow
          shadow-mapSize={[1024, 1024]}
        />

        <NatureEnvironment isNight={isNight} />
        <IndustrialCompound isNight={isNight} />
        <ContactShadows position={[0, 0.05, 0]} opacity={0.32} scale={34} blur={2.0} far={8} />

        {/* Primary & Background Wind Turbines */}
        <WindTurbine position={[-7.6, 0, -2.2]} windKw={windKw} showLabels={showLabels} onSelect={onSelectUnit} />
        <WindTurbine position={[-13.5, 0, -9.5]} windKw={windKw} showLabels={false} onSelect={onSelectUnit} scale={0.85} isSecondary />

        {/* Solar, BESS, PEM Stack & Storage */}
        <SolarFarm position={[-5.8, 0, 2.3]} solarKw={solarKw} showLabels={showLabels} onSelect={onSelectUnit} />
        <BESSContainer position={[-1.8, 0, 0]} socPct={socPct} bessKw={bessKw} showLabels={showLabels} onSelect={onSelectUnit} />
        <PEMElectrolyzerSkid position={[2.2, 0, 0]} mode={mode} stackKw={stackKw} h2Rate={h2Rate} showLabels={showLabels} onSelect={onSelectUnit} />
        <HydrogenStorageFarm position={[6.5, 0, 0]} fillPct={tankFill} pressureBar={pressure} showLabels={showLabels} onSelect={onSelectUnit} />

        {/* Live Energy, Water & H2 Pipelines */}
        <IndustrialPipe start={[-7.6, 0.38, -2.2]} end={[-2.9, 0.38, -0.2]} flowColor="#0284c7" flowSpeed={windKw / 600} active={windKw > 20} />
        <IndustrialPipe start={[-4.5, 0.38, 1.8]} end={[-2.9, 0.38, 0.3]} flowColor="#f59e0b" flowSpeed={solarKw / 400} active={solarKw > 20} />
        <IndustrialPipe start={[-0.6, 0.48, 0]} end={[0.6, 0.48, 0]} flowColor="#22c55e" flowSpeed={stackKw / 500} active={stackKw > 50} />
        <IndustrialPipe start={[2.2, 0.48, -3.0]} end={[2.2, 0.48, -1.1]} flowColor="#60a5fa" flowSpeed={0.8} active={h2Rate > 0.2} />
        <IndustrialPipe start={[3.8, 0.58, 0]} end={[5.4, 0.58, 0]} flowColor="#0ea5e9" flowSpeed={h2Rate / 12} active={h2Rate > 0.2} />

        <OrbitControls
          ref={controlsRef}
          enableDamping
          dampingFactor={0.08}
          maxPolarAngle={Math.PI / 2.15}
          minDistance={4.5}
          maxDistance={28}
        />
        <CameraRig preset={camPreset} controlsRef={controlsRef} />
      </Canvas>
    </div>
  );
}