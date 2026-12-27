import React, { useId } from 'react';

interface NeuralBackdropProps {
  variant?: 'workspace' | 'auth';
}

/**
 * Lightweight SVG + CSS AI neural-network background visualization.
 * Adapts automatically to Light (Aqua/Mint/Cyan/Sky) and Dark (Deep Navy/Cyan/Turquoise/Violet)
 * themes via CSS custom properties, stays non-interactive (pointer-events: none), and respects
 * prefers-reduced-motion.
 */
export const NeuralBackdrop: React.FC<NeuralBackdropProps> = ({ variant = 'workspace' }) => {
  const uid = useId().replace(/:/g, '');
  const gradCoreId = `neural-core-${uid}`;
  const gradWaveAId = `neural-wave-a-${uid}`;
  const gradWaveBId = `neural-wave-b-${uid}`;

  return (
    <div className={`neural-backdrop neural-backdrop--${variant}`} aria-hidden="true">
      <svg
        className="neural-backdrop-svg"
        viewBox="0 0 1440 900"
        preserveAspectRatio="xMidYMid slice"
        fill="none"
      >
        <defs>
          <radialGradient id={gradCoreId} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="var(--neural-core-glow)" stopOpacity="1" />
            <stop offset="60%" stopColor="var(--neural-wave-2)" stopOpacity="0.45" />
            <stop offset="100%" stopColor="transparent" stopOpacity="0" />
          </radialGradient>

          <linearGradient id={gradWaveAId} x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="var(--neural-node)" stopOpacity="0.45" />
            <stop offset="55%" stopColor="var(--neural-node-teal)" stopOpacity="0.32" />
            <stop offset="100%" stopColor="var(--neural-node-alt)" stopOpacity="0.35" />
          </linearGradient>

          <linearGradient id={gradWaveBId} x1="100%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="var(--neural-node-alt)" stopOpacity="0.34" />
            <stop offset="50%" stopColor="var(--neural-node)" stopOpacity="0.28" />
            <stop offset="100%" stopColor="var(--neural-node-teal)" stopOpacity="0.18" />
          </linearGradient>
        </defs>

        {/* Ambient Neural Core Halos */}
        <circle cx="1165" cy="235" r="290" fill={`url(#${gradCoreId})`} />
        <circle cx="245" cy="720" r="240" fill={`url(#${gradCoreId})`} opacity="0.6" />

        {/* Flowing Digital Neural Wave Ribbons */}
        <path
          d="M -60 720 C 210 610, 420 790, 720 670 C 1020 550, 1230 660, 1510 510"
          stroke={`url(#${gradWaveAId})`}
          strokeWidth="1.6"
          fill="none"
          opacity="0.7"
        />
        <path
          d="M -40 765 C 240 660, 480 830, 780 715 C 1060 605, 1260 695, 1520 560"
          stroke={`url(#${gradWaveBId})`}
          strokeWidth="1.15"
          strokeDasharray="6 6"
          fill="none"
          opacity="0.58"
        />
        <path
          d="M 420 -30 C 660 110, 880 55, 1140 205 C 1295 295, 1380 265, 1490 340"
          stroke={`url(#${gradWaveAId})`}
          strokeWidth="1.35"
          fill="none"
          opacity="0.5"
        />

        {/* Stylized Upper-Right AI Brain / Neural Graph Constellation */}
        <g opacity="0.88">
          {/* Outer Synaptic Orbit Rings */}
          <ellipse
            cx="1165"
            cy="235"
            rx="165"
            ry="112"
            transform="rotate(-14 1165 235)"
            stroke="var(--neural-line)"
            strokeWidth="1"
            strokeDasharray="4 6"
          />
          <ellipse
            cx="1165"
            cy="235"
            rx="105"
            ry="72"
            transform="rotate(18 1165 235)"
            stroke="var(--neural-line-alt)"
            strokeWidth="1"
          />

          {/* Neural Synaptic Connections */}
          <g stroke="var(--neural-line)" strokeWidth="1.15">
            <line x1="1030" y1="190" x2="1115" y2="145" />
            <line x1="1115" y1="145" x2="1210" y2="132" />
            <line x1="1210" y1="132" x2="1295" y2="180" />
            <line x1="1295" y1="180" x2="1335" y2="262" />
            <line x1="1335" y1="262" x2="1265" y2="338" />
            <line x1="1265" y1="338" x2="1160" y2="352" />
            <line x1="1160" y1="352" x2="1062" y2="305" />
            <line x1="1062" y1="305" x2="1030" y2="190" />

            {/* Cross-Hemisphere Neural Mesh */}
            <line x1="1030" y1="190" x2="1165" y2="235" />
            <line x1="1115" y1="145" x2="1165" y2="235" />
            <line x1="1210" y1="132" x2="1165" y2="235" />
            <line x1="1295" y1="180" x2="1165" y2="235" />
            <line x1="1335" y1="262" x2="1165" y2="235" />
            <line x1="1265" y1="338" x2="1165" y2="235" />
            <line x1="1160" y1="352" x2="1165" y2="235" />
            <line x1="1062" y1="305" x2="1165" y2="235" />

            {/* Peripheral Bridge Connections */}
            <line x1="935" y1="242" x2="1030" y2="190" strokeOpacity="0.65" />
            <line x1="960" y1="358" x2="1062" y2="305" strokeOpacity="0.65" />
            <line x1="1335" y1="262" x2="1405" y2="225" strokeOpacity="0.65" />
          </g>

          <g stroke="var(--neural-line-alt)" strokeWidth="1.05">
            <line x1="1115" y1="145" x2="1265" y2="338" />
            <line x1="1210" y1="132" x2="1062" y2="305" />
            <line x1="1030" y1="190" x2="1295" y2="180" />
            <line x1="1062" y1="305" x2="1335" y2="262" />
          </g>

          {/* Neural Nodes & Focal Core */}
          <circle cx="1165" cy="235" r="16" fill="var(--neural-core-glow)" className="neural-node-pulse" />
          <circle cx="1165" cy="235" r="6" fill="var(--neural-node)" />

          <circle cx="1030" cy="190" r="4" fill="var(--neural-node)" />
          <circle cx="1115" cy="145" r="4.5" fill="var(--neural-node-teal)" />
          <circle cx="1210" cy="132" r="4" fill="var(--neural-node-alt)" />
          <circle cx="1295" cy="180" r="4.5" fill="var(--neural-node)" />
          <circle cx="1335" cy="262" r="4" fill="var(--neural-node-teal)" />
          <circle cx="1265" cy="338" r="4.5" fill="var(--neural-node-alt)" />
          <circle cx="1160" cy="352" r="4" fill="var(--neural-node)" />
          <circle cx="1062" cy="305" r="4.5" fill="var(--neural-node-teal)" />

          {/* Secondary Accent Nodes + Soft Halos */}
          <circle cx="935" cy="242" r="10" fill="var(--neural-wave-1)" className="neural-node-pulse neural-node-pulse-delay" />
          <circle cx="935" cy="242" r="3" fill="var(--neural-node)" />
          <circle cx="960" cy="358" r="3" fill="var(--neural-node-alt)" />
          <circle cx="1405" cy="225" r="3" fill="var(--neural-node-teal)" />
        </g>

        {/* Secondary Lower-Left Constellation Counterweight */}
        <g opacity="0.72">
          <g stroke="var(--neural-line)" strokeWidth="1">
            <line x1="115" y1="670" x2="210" y2="625" />
            <line x1="210" y1="625" x2="310" y2="682" />
            <line x1="310" y1="682" x2="245" y2="770" />
            <line x1="245" y1="770" x2="145" y2="750" />
            <line x1="145" y1="750" x2="115" y2="670" />
            <line x1="210" y1="625" x2="245" y2="770" stroke="var(--neural-line-alt)" />
          </g>
          <circle cx="210" cy="625" r="4" fill="var(--neural-node-teal)" />
          <circle cx="310" cy="682" r="10" fill="var(--neural-wave-1)" className="neural-node-pulse" />
          <circle cx="310" cy="682" r="3.5" fill="var(--neural-node)" />
          <circle cx="245" cy="770" r="4" fill="var(--neural-node-alt)" />
          <circle cx="145" cy="750" r="3" fill="var(--neural-node)" />
          <circle cx="115" cy="670" r="3.5" fill="var(--neural-node-teal)" />
        </g>

        {/* Subtle Ambient Digital Particles */}
        <g opacity="0.65">
          <circle cx="520" cy="145" r="2" fill="var(--neural-node)" />
          <circle cx="685" cy="95" r="2.2" fill="var(--neural-node-teal)" />
          <circle cx="815" cy="215" r="1.8" fill="var(--neural-node-alt)" />
          <circle cx="480" cy="520" r="2" fill="var(--neural-node)" />
          <circle cx="650" cy="620" r="2.4" fill="var(--neural-node-teal)" />
          <circle cx="860" cy="545" r="2" fill="var(--neural-node-alt)" />
          <circle cx="1060" cy="690" r="2.2" fill="var(--neural-node)" />
          <circle cx="1290" cy="585" r="2.5" fill="var(--neural-node-teal)" />
          <circle cx="1370" cy="740" r="2" fill="var(--neural-node-alt)" />
        </g>
      </svg>
    </div>
  );
};
