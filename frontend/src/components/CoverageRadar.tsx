import React from 'react';
import { Compass } from 'lucide-react';
import type { CoverageRadarData } from '../types';

interface CoverageRadarProps {
  coverage: CoverageRadarData;
}

function polarToCartesian(cx: number, cy: number, r: number, angleDeg: number) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return {
    x: cx + r * Math.cos(rad),
    y: cy + r * Math.sin(rad),
  };
}

function describeArcSlice(
  cx: number,
  cy: number,
  innerR: number,
  outerR: number,
  startAngle: number,
  endAngle: number
) {
  const p1 = polarToCartesian(cx, cy, outerR, endAngle);
  const p2 = polarToCartesian(cx, cy, outerR, startAngle);
  const p3 = polarToCartesian(cx, cy, innerR, startAngle);
  const p4 = polarToCartesian(cx, cy, innerR, endAngle);
  return [
    `M ${p1.x} ${p1.y}`,
    `A ${outerR} ${outerR} 0 0 0 ${p2.x} ${p2.y}`,
    `L ${p3.x} ${p3.y}`,
    `A ${innerR} ${innerR} 0 0 1 ${p4.x} ${p4.y}`,
    'Z',
  ].join(' ');
}

const STATUS_STYLE = {
  good: { fill: 'rgba(16, 185, 129, 0.35)', stroke: '#34d399', text: 'text-emerald-300' },
  sparse: { fill: 'rgba(245, 158, 11, 0.35)', stroke: '#fbbf24', text: 'text-amber-300' },
  missing: { fill: 'rgba(244, 63, 94, 0.16)', stroke: 'rgba(244, 63, 94, 0.55)', text: 'text-rose-300' },
};

export const CoverageRadar: React.FC<CoverageRadarProps> = ({ coverage }) => {
  const cx = 80;
  const cy = 80;

  return (
    <div className="rounded-xl bg-black/45 border border-white/10 p-3 space-y-2">
      <div className="flex items-center justify-between text-xs">
        <span className="font-bold text-zinc-200 flex items-center gap-1.5">
          <Compass className="w-3.5 h-3.5 text-sky-400" />
          360° 视角覆盖诊断
        </span>
        <span
          className={`font-mono font-bold text-[11px] ${
            coverage.coverage_pct >= 85
              ? 'text-emerald-300'
              : coverage.coverage_pct >= 55
                ? 'text-amber-300'
                : 'text-rose-300'
          }`}
        >
          覆盖率 {coverage.coverage_pct}%
        </span>
      </div>

      <div className="flex items-center gap-3">
        <svg viewBox="0 0 160 160" className="w-32 h-32 shrink-0">
          {coverage.sectors.map((sec, idx) => {
            const angle = idx * 45;
            const start = angle - 20;
            const end = angle + 20;
            const st = STATUS_STYLE[sec.status];
            const countPos = polarToCartesian(cx, cy, 42, angle);
            const dirPos = polarToCartesian(cx, cy, 68, angle);
            return (
              <g key={sec.name}>
                <path
                  d={describeArcSlice(cx, cy, 24, 56, start, end)}
                  fill={st.fill}
                  stroke={st.stroke}
                  strokeWidth={1.2}
                />
                <text
                  x={countPos.x}
                  y={countPos.y}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fill="#ffffff"
                  fontSize="9"
                  fontWeight="700"
                >
                  {sec.count > 0 ? sec.count : '·'}
                </text>
                <text
                  x={dirPos.x}
                  y={dirPos.y}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fill={sec.status === 'missing' ? '#fda4af' : '#a1a1aa'}
                  fontSize="8.5"
                  fontWeight="600"
                >
                  {sec.name}
                </text>
              </g>
            );
          })}

          {/* Center Top-View Indicator */}
          <circle
            cx={cx}
            cy={cy}
            r={18}
            fill={STATUS_STYLE[coverage.top_status].fill}
            stroke={STATUS_STYLE[coverage.top_status].stroke}
            strokeWidth={1.5}
          />
          <text
            x={cx}
            y={cy - 4}
            textAnchor="middle"
            fill="#e4e4e7"
            fontSize="7.5"
            fontWeight="700"
          >
            顶视
          </text>
          <text
            x={cx}
            y={cy + 7}
            textAnchor="middle"
            fill="#ffffff"
            fontSize="9.5"
            fontFamily="JetBrains Mono, Consolas, monospace"
            fontWeight="700"
          >
            {coverage.top_count}
          </text>
        </svg>

        <div className="flex-1 min-w-0 space-y-1.5">
          <p className="text-[11px] text-zinc-300 leading-snug">{coverage.suggestion}</p>
          <div className="flex flex-wrap gap-2 text-[10px] text-zinc-400">
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-emerald-400" /> ≥2张
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-amber-400" /> 1张
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-rose-500/70" /> 盲区
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
