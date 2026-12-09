"use client";

import {
  ELECTRODES,
  effectCutoff,
  regionName,
  scoreChangeIfRemoved,
} from "@/lib/eegExplanation";
import type { ResearchAttribution } from "@/lib/types";

const SIZE = 240;
const CENTRE_X = 120;
const CENTRE_Y = 132;
const RADIUS = 98;

/**
 * Top-down 10-20 head map. Red electrodes pushed the AI towards an alert,
 * blue ones pushed against it; stronger effects are more saturated.
 */
export function EegHeadMap({
  attribution,
  largest,
}: {
  attribution: ResearchAttribution;
  largest: number;
}) {
  return (
    <figure className="m-0">
      <svg
        viewBox={`0 0 ${SIZE} 240`}
        className="mx-auto block w-full max-w-[260px]"
        role="img"
        aria-label="Head map of electrodes that influenced the AI"
      >
        <polygon
          points={`${CENTRE_X - 11},${CENTRE_Y - RADIUS + 3} ${CENTRE_X},${CENTRE_Y - RADIUS - 14} ${CENTRE_X + 11},${CENTRE_Y - RADIUS + 3}`}
          fill="var(--color-surface-soft)"
          stroke="var(--color-rule-strong)"
          strokeWidth="1.5"
        />
        <ellipse
          cx={CENTRE_X - RADIUS - 3}
          cy={CENTRE_Y}
          rx="8"
          ry="20"
          fill="var(--color-surface-soft)"
          stroke="var(--color-rule-strong)"
          strokeWidth="1.5"
        />
        <ellipse
          cx={CENTRE_X + RADIUS + 3}
          cy={CENTRE_Y}
          rx="8"
          ry="20"
          fill="var(--color-surface-soft)"
          stroke="var(--color-rule-strong)"
          strokeWidth="1.5"
        />
        <circle
          cx={CENTRE_X}
          cy={CENTRE_Y}
          r={RADIUS}
          fill="var(--color-surface-soft)"
          stroke="var(--color-rule-strong)"
          strokeWidth="1.5"
        />
        <text
          x={CENTRE_X}
          y="12"
          textAnchor="middle"
          fontSize="10"
          fill="var(--color-ink-muted)"
        >
          Nose
        </text>
        <text
          x="2"
          y={CENTRE_Y + 38}
          fontSize="10"
          fill="var(--color-ink-muted)"
        >
          Left
        </text>
        <text
          x={SIZE - 2}
          y={CENTRE_Y + 38}
          textAnchor="end"
          fontSize="10"
          fill="var(--color-ink-muted)"
        >
          Right
        </text>

        {attribution.channelScores.map((channel) => {
          const info = ELECTRODES[channel.label];
          if (!info) return null;
          const change = scoreChangeIfRemoved(channel);
          const strength = Math.min(1, Math.abs(change) / largest);
          const significant = Math.abs(change) >= effectCutoff(largest);
          const supported = change < 0;
          const fill = !significant
            ? "var(--color-canvas)"
            : supported
              ? "var(--color-red)"
              : "var(--color-teal)";
          const opacity = significant ? 0.3 + 0.7 * strength : 1;
          const darkText = !significant || opacity < 0.6;
          const x = CENTRE_X + info.x * RADIUS * 0.94;
          const y = CENTRE_Y - info.y * RADIUS * 0.94;
          const effect = !significant
            ? "little effect on the AI score"
            : supported
              ? `pushed towards an alert (score falls by ${Math.abs(change).toFixed(2)} without it)`
              : `pushed against an alert (score rises by ${Math.abs(change).toFixed(2)} without it)`;
          return (
            <g key={channel.label}>
              <title>{`${channel.label} · ${regionName(channel.label)} · ${effect}`}</title>
              <circle
                cx={x}
                cy={y}
                r="13.5"
                fill={fill}
                fillOpacity={opacity}
                stroke={significant ? fill : "var(--color-rule-strong)"}
                strokeWidth="1.5"
              />
              <text
                x={x}
                y={y + 3.5}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="600"
                fill={darkText ? "var(--color-ink)" : "#ffffff"}
              >
                {channel.label}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption className="mt-2 flex flex-wrap justify-center gap-x-4 gap-y-1 text-xs text-ink-muted">
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-3 w-3 rounded-full bg-red"
            aria-hidden="true"
          />
          Towards an alert
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-3 w-3 rounded-full bg-teal"
            aria-hidden="true"
          />
          Against an alert
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-3 w-3 rounded-full border border-rule-strong bg-canvas"
            aria-hidden="true"
          />
          Little effect
        </span>
      </figcaption>
    </figure>
  );
}
