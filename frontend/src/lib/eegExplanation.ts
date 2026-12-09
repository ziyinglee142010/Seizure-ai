/**
 * Plain-language helpers for explaining SeizureTransformer flags to clinicians.
 *
 * Pure functions only (no React), so the wording and rules are easy to review.
 * Everything here describes what the model reacted to. None of it is a
 * diagnosis or a seizure-onset localisation.
 */
import type { EegAnnotationEvent, ResearchAttribution } from "./types";

export type Side = "left" | "right" | "midline";
type Channel = ResearchAttribution["channelScores"][number];

/** A score change smaller than this is always treated as "little effect". */
export const MIN_EFFECT = 0.01;
/** Electrodes below this share of the strongest effect are shown as "little effect". */
export const RELATIVE_EFFECT = 0.25;
/** Electrographic seizures usually last at least 10 seconds. */
export const SHORT_EVENT_SECONDS = 10;
/** Recording markers within this distance of a flag are shown as "nearby". */
export const NEARBY_MARKER_SECONDS = 60;

interface ElectrodeInfo {
  /** Head-map position: x from -1 (left) to 1 (right), y from -1 (back) to 1 (nose). */
  x: number;
  y: number;
  region: string;
  nearEyes?: boolean;
}

/** International 10-20 system, 19 scalp electrodes, older T3/T4/T5/T6 names. */
export const ELECTRODES: Record<string, ElectrodeInfo> = {
  Fp1: { x: -0.29, y: 0.82, region: "frontopolar", nearEyes: true },
  Fp2: { x: 0.29, y: 0.82, region: "frontopolar", nearEyes: true },
  F7: { x: -0.7, y: 0.5, region: "anterior temporal", nearEyes: true },
  F3: { x: -0.37, y: 0.4, region: "frontal" },
  Fz: { x: 0, y: 0.38, region: "frontal" },
  F4: { x: 0.37, y: 0.4, region: "frontal" },
  F8: { x: 0.7, y: 0.5, region: "anterior temporal", nearEyes: true },
  T3: { x: -0.83, y: 0, region: "mid-temporal" },
  C3: { x: -0.41, y: 0, region: "central" },
  Cz: { x: 0, y: 0, region: "vertex" },
  C4: { x: 0.41, y: 0, region: "central" },
  T4: { x: 0.83, y: 0, region: "mid-temporal" },
  T5: { x: -0.7, y: -0.5, region: "posterior temporal" },
  P3: { x: -0.37, y: -0.4, region: "parietal" },
  Pz: { x: 0, y: -0.38, region: "parietal" },
  P4: { x: 0.37, y: -0.4, region: "parietal" },
  T6: { x: 0.7, y: -0.5, region: "posterior temporal" },
  O1: { x: -0.29, y: -0.82, region: "occipital" },
  O2: { x: 0.29, y: -0.82, region: "occipital" },
};

/** 10-20 convention: odd numbers left, even numbers right, "z" midline. */
export function sideOf(label: string): Side {
  const last = label.slice(-1).toLowerCase();
  if (last === "z") return "midline";
  const digit = Number(last);
  if (Number.isNaN(digit)) return "midline";
  return digit % 2 === 1 ? "left" : "right";
}

/** "left parietal", "midline frontal", "vertex". */
export function regionName(label: string): string {
  const info = ELECTRODES[label];
  if (!info) return label;
  if (info.region === "vertex") return "vertex (top of the head)";
  return `${sideOf(label)} ${info.region}`;
}

/** Smallest score change shown as a real effect, given the strongest one. */
export function effectCutoff(largest: number): number {
  return Math.max(MIN_EFFECT, RELATIVE_EFFECT * largest);
}

/** Change in AI score if the electrode is removed (negative = it supported the flag). */
export function scoreChangeIfRemoved(channel: Channel): number {
  return -(channel.occlusionScoreDrop ?? 0);
}

export interface EffectSplit {
  raised: Channel[];
  heldDown: Channel[];
  /** Largest absolute effect, for scaling bars and the head map. */
  largest: number;
}

/** Electrodes that pushed the AI towards (raised) or away from (heldDown) an alert. */
export function splitByEffect(attribution: ResearchAttribution): EffectSplit {
  const channels = attribution.channelScores.filter(
    (channel) => typeof channel.occlusionScoreDrop === "number",
  );
  const drop = (channel: Channel) => channel.occlusionScoreDrop ?? 0;
  const largest = Math.max(...channels.map((c) => Math.abs(drop(c))), 1e-9);
  const cutoff = effectCutoff(largest);
  return {
    raised: channels
      .filter((channel) => drop(channel) >= cutoff)
      .sort((a, b) => drop(b) - drop(a)),
    heldDown: channels
      .filter((channel) => drop(channel) <= -cutoff)
      .sort((a, b) => drop(a) - drop(b)),
    largest,
  };
}

export interface TimeFocus {
  /** Absolute recording seconds of the most influential stretch. */
  peakStart: number;
  peakEnd: number;
  /** Per-bin influence, 0..1, aligned with attribution.timeBins. */
  intensities: number[];
  contextStart: number;
  contextEnd: number;
}

export function timeFocus(attribution: ResearchAttribution): TimeFocus | null {
  const bins = attribution.timeBins;
  if (!bins.length) return null;
  const totals = bins.map((bin) =>
    bin.channelScores.reduce((sum, value) => sum + Math.abs(value), 0),
  );
  const peak = Math.max(...totals, 1e-12);
  const index = totals.indexOf(peak);
  const at = (offset: number) => attribution.windowStartSeconds + offset;
  return {
    peakStart: at(bins[index].startSeconds),
    peakEnd: at(bins[index].endSeconds),
    intensities: totals.map((total) => total / peak),
    contextStart: at(bins[0].startSeconds),
    contextEnd: at(bins[bins.length - 1].endSeconds),
  };
}

/** One-sentence description of what the AI reacted to. */
export function whatTheAiSaw(
  split: EffectSplit,
  focus: TimeFocus | null,
): string {
  const top = split.raised.slice(0, 3);
  if (!top.length) {
    return "No single electrode stood out: the AI reacted to the recording as a whole at this moment.";
  }
  const sides = new Set(top.map((channel) => sideOf(channel.label)));
  const where =
    sides.size === 1 && !sides.has("midline")
      ? `mainly on the ${[...sides][0]} side`
      : sides.has("left") && sides.has("right")
        ? "on both sides of the head"
        : "around the midline";
  const regions = joinWords(
    top.map((channel) => `${regionName(channel.label)} (${channel.label})`),
  );
  const when = focus
    ? `, strongest at ${clock(focus.peakStart)}–${clock(focus.peakEnd)}`
    : "";
  return `The AI reacted to activity ${where}: ${regions}${when}.`;
}

export type PromptLevel = "caution" | "check" | "info";

export interface ReviewPrompt {
  level: PromptLevel;
  title: string;
  detail: string;
  /** Recording time to jump to when the prompt is selected. */
  seconds?: number;
}

/** Practical things a clinician should check before relying on this flag. */
export function reviewPrompts(
  attribution: ResearchAttribution,
  split: EffectSplit,
  focus: TimeFocus | null,
  markers: EegAnnotationEvent[],
): ReviewPrompt[] {
  const prompts: ReviewPrompt[] = [];
  const duration =
    attribution.windowEndSeconds - attribution.windowStartSeconds;

  if (attribution.crossesModelWindowBoundary) {
    prompts.push({
      level: "caution",
      title: "Falls on a processing boundary",
      detail:
        "The AI reads the EEG in 1-minute blocks. This flag sits where two blocks meet, where its scores can be artificially high.",
      seconds: attribution.windowStartSeconds,
    });
  }

  const topRaised = split.raised.slice(0, 4);
  const nearEyes = topRaised.filter(
    (channel) => ELECTRODES[channel.label]?.nearEyes,
  );
  if (topRaised.length && nearEyes.length * 2 >= topRaised.length) {
    prompts.push({
      level: "check",
      title: "Electrodes near the eyes involved",
      detail: `${joinWords(nearEyes.map((c) => c.label))} sit close to the eyes. Check for eye movements or blinks at this time.`,
      seconds: focus?.peakStart,
    });
  }

  if (duration < SHORT_EVENT_SECONDS) {
    prompts.push({
      level: "check",
      title: `Short event (${Math.round(duration)} s)`,
      detail:
        "Electrographic seizures usually last at least 10 seconds. Brief bursts are often artifacts — confirm on the EEG.",
      seconds: attribution.windowStartSeconds,
    });
  }

  if (attribution.score < attribution.threshold * 1.5) {
    prompts.push({
      level: "info",
      title: "Only just above the alert level",
      detail: `The AI score (${attribution.score.toFixed(2)}) is close to the alert level (${attribution.threshold.toFixed(2)}).`,
    });
  }

  for (const marker of nearbyMarkers(attribution, markers)) {
    prompts.push({
      level: marker.event.kind === "seizure_event" ? "check" : "info",
      title: `${markerLabel(marker.event)} ${marker.relation}`,
      detail: `Recording marker at ${clock(marker.event.onsetSeconds)}. Compare it with the AI flag.`,
      seconds: marker.event.onsetSeconds,
    });
  }

  return prompts;
}

export interface NearbyMarker {
  event: EegAnnotationEvent;
  /** "during this flag", "6 s after", "2 min before" ... */
  relation: string;
}

export function nearbyMarkers(
  attribution: ResearchAttribution,
  markers: EegAnnotationEvent[],
): NearbyMarker[] {
  const start = attribution.windowStartSeconds;
  const end = attribution.windowEndSeconds;
  return markers
    .map((event) => {
      const eventEnd = event.onsetSeconds + Math.max(0, event.durationSeconds);
      if (event.onsetSeconds <= end && eventEnd >= start) {
        return { event, distance: 0, relation: "during this flag" };
      }
      const before = start - eventEnd;
      const after = event.onsetSeconds - end;
      const distance = before > 0 ? before : after;
      return {
        event,
        distance,
        relation: `${durationText(distance)} ${before > 0 ? "before" : "after"}`,
      };
    })
    .filter((item) => item.distance <= NEARBY_MARKER_SECONDS)
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 3)
    .map(({ event, relation }) => ({ event, relation }));
}

export function markerLabel(event: EegAnnotationEvent): string {
  if (event.kind === "seizure_event") return "Seizure marker";
  if (event.kind === "manual_annotation") return "Clinician note";
  return "Recording marker";
}

function durationText(seconds: number): string {
  const rounded = Math.max(1, Math.round(seconds));
  return rounded < 120 ? `${rounded} s` : `${Math.round(rounded / 60)} min`;
}

function joinWords(words: string[]): string {
  if (words.length <= 1) return words.join("");
  return `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}`;
}

/** "4:08", "1:00:04". */
export function clock(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  const mm = String(minutes).padStart(hours ? 2 : 1, "0");
  const ss = String(secs).padStart(2, "0");
  return hours ? `${hours}:${mm}:${ss}` : `${mm}:${ss}`;
}
